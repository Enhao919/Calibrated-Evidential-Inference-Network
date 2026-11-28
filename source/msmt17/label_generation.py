import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from occreid.data import cache_path, read_label
from occreid.vei_labels import GROUPS, PART_NAMES, SCHEMA, convert_heatmaps, validate_manifest

STAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("REID_LABEL_INPUTS", ".")).expanduser().resolve()
LABELS = Path(os.environ.get("REID_LABEL_OUTPUTS", "converted")).expanduser().resolve()
MODELS = Path(os.environ.get("REID_LABEL_ASSETS", "external-models")).expanduser().resolve()
OCC_DUKE = "Occluded_Duke"
DUKE = "DukeMTMC-reID"
POSE_MODEL = MODELS / "shufflenetv2k16-210820-232500-cocokp-slurm726069-edge513-o10s-7189450a.pkl"
MASK_MODEL = MODELS / "model_final_f10217.pkl"
D2_CONFIG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
COMMON = ("bounding_box_train", "bounding_box_test", "query")
GROUPS_BY_DATASET = {"MSMT17_V1": ("train", "test")}

@dataclass(frozen=True)
class Group:
    dataset: str
    split: str
    files: tuple

    @property
    def cache(self):
        return LABELS / self.dataset / self.split

def listing(root, names, split):
    paths = []
    for name in names:
        for line in (root / f"list_{name}.txt").read_text().splitlines():
            if line.strip():
                paths.append(root / split / line.split()[0])
    return tuple(sorted(paths))

def groups():
    result = []
    for dataset, splits in GROUPS_BY_DATASET.items():
        images = ROOT / dataset
        for split in splits:
            if dataset == "MSMT17_V1":
                names = ("train", "val") if split == "train" else ("query", "gallery")
                files = listing(images, names, split)
            else:
                files = tuple(sorted(p for p in (images / split).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()))
            if not files or len({p.name for p in files}) != len(files):
                raise ValueError(f"Missing images or ambiguous filenames in {dataset}/{split}")
            result.append(Group(dataset, split, files))
    return result

class Crops(Dataset):
    def __init__(self, paths, pose_preprocess, size_limits, use_bgr):
        self.paths = paths
        self.preprocess = pose_preprocess
        self.short_edge, self.long_edge = size_limits
        self.use_bgr = use_bgr

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        pose, _, _ = self.preprocess(image, [], {"file_name": str(path)})
        scale = min(self.short_edge / min(width, height), self.long_edge / max(width, height))
        shape = (int(width * scale + 0.5), int(height * scale + 0.5))
        original = np.asarray(image, dtype=np.uint8)
        if self.use_bgr:
            original = original[:, :, ::-1]
        resized = cv2.resize(original, shape, interpolation=cv2.INTER_LINEAR)
        detector = {"image": torch.as_tensor(np.ascontiguousarray(resized.transpose(2, 0, 1))),
                    "width": width, "height": height}
        return path, pose, detector

def collate(samples):
    return samples

class Teachers:
    def __init__(self, short_edge, long_edge):
        import openpifpaf
        if not hasattr(Image, 'LINEAR'):
            Image.LINEAR = Image.Resampling.BILINEAR
        from detectron2.config import get_cfg
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.model_zoo import get_config_file
        from detectron2.modeling import build_model

        self.pose = openpifpaf.Predictor(checkpoint=str(POSE_MODEL))
        cfg = get_cfg()
        cfg.merge_from_file(get_config_file(D2_CONFIG))
        cfg.MODEL.DEVICE = "cuda"
        cfg.MODEL.WEIGHTS = str(MASK_MODEL)
        if short_edge:
            cfg.INPUT.MIN_SIZE_TEST = short_edge
            cfg.INPUT.MAX_SIZE_TEST = long_edge
        self.detector = build_model(cfg).eval()
        DetectionCheckpointer(self.detector).load(cfg.MODEL.WEIGHTS)
        self.limits = (cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST)
        self.bgr = cfg.INPUT.FORMAT == "BGR"

    @torch.inference_mode()
    def batch(self, records):
        by_shape = defaultdict(list)
        for index, (_, view, _) in enumerate(records):
            by_shape[tuple(view.shape)].append(index)
        heatmaps = [None] * len(records)
        for indices in by_shape.values():
            tensors = torch.stack([records[index][1] for index in indices]).to(self.pose.device)
            cif, caf = self.pose.model(tensors)
            confidence = torch.cat((cif[:, :, 1], caf[:, :, 1]), dim=1).float().cpu().numpy()
            for index, value in zip(indices, confidence):
                heatmaps[index] = value
        detectors = [record[2] for record in records]
        detected = self.detector(detectors)
        for (path, _, item), fields, prediction in zip(records, heatmaps, detected):
            height, width = item["height"], item["width"]
            instances = prediction["instances"]
            person = instances[instances.pred_classes == 0]
            if len(person) == 0:
                label = np.full((height, width), 255, dtype=np.uint8)
                confidence = np.zeros_like(label, dtype=np.float32)
                yield path, label, confidence, "no_person_detection", hashlib.sha256(fields.tobytes()).hexdigest()
                continue
            boxes = person.pred_boxes.tensor
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            center = boxes.new_tensor([width / 2, height / 2])
            index = (centers - center).square().sum(dim=1).argmin().item()
            mask = person.pred_masks[index].cpu().numpy().astype(np.uint8)
            reduced = cv2.resize(mask, (fields.shape[2], fields.shape[1]), interpolation=cv2.INTER_LINEAR)
            scored = np.maximum(fields, 0) * reduced
            # Nearest-neighbor expansion commutes with the pointwise part classifier.
            reduced_label, _ = convert_heatmaps(scored, scored.shape[1:])
            grid = torch.from_numpy(reduced_label).float()[None, None]
            label = torch.nn.functional.interpolate(grid, size=(height, width), mode="nearest")[0, 0].to(torch.uint8).numpy()
            confidence = np.ones((height, width), dtype=np.float32)
            yield path, label, confidence, "generated_bpbreid_pifpaf_maskrcnn", hashlib.sha256(scored.tobytes()).hexdigest()

def write_cache(file, label, confidence, reason, teacher_digest):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(file.name + ".pending")
    usable = bool(np.any((label > 0) & (label < 9) & (confidence > 0.2)))
    with temporary.open("wb") as out:
        np.savez_compressed(out, label=label, confidence=confidence, reason=reason,
                            schema=SCHEMA, teacher_sha256=teacher_digest, usable=usable)
    os.replace(temporary, file)
    return usable

def load_inputs(teacher, files, options):
    dataset = Crops(files, teacher.pose.preprocess, teacher.limits, teacher.bgr)
    return DataLoader(dataset, batch_size=options.batch, shuffle=False, num_workers=options.workers,
                      collate_fn=collate, pin_memory=False)

def official_digests():
    cache = LABELS / OCC_DUKE / "bounding_box_train"
    manifest = validate_manifest(cache)
    return cache, {entry["image"]: entry for entry in manifest["entries"]}

def reuse_duke_train(plan):
    official, digests = official_digests()
    group = next(group for group in plan if group.dataset == DUKE and group.split == "bounding_box_train")
    for path in group.files:
        if path.name in digests:
            reference = ROOT / OCC_DUKE / group.split / path.name
            if reference.read_bytes() != path.read_bytes():
                raise ValueError(f"Same image name but different images: {path}")
            source = cache_path(official, reference)
            target = cache_path(group.cache, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(source, target)
    print(f"Reused {len(digests)} author masks for identical Duke training crops", flush=True)

def manifest_group(group, source="generated", limits=None):
    manifest_file = group.cache / "manifest.json"
    if manifest_file.is_file():
        return True
    if not all(cache_path(group.cache, path).is_file() for path in group.files):
        return False
    with (group.cache / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_file.is_file():
            return True
        original = official_digests()[1] if group.dataset == DUKE and group.split == "bounding_box_train" else {}
        usability = {"usable": 0, "empty": 0, "no_person": 0, "author": 0}
        entries = []
        for path in group.files:
            cache = cache_path(group.cache, path)
            digest = hashlib.sha256(cache.read_bytes()).hexdigest()
            with np.load(cache, allow_pickle=False) as contents:
                if path.name in original and "teacher_sha256" not in contents:
                    prior = original[path.name]
                    if digest != prior["cache_sha256"]:
                        raise ValueError(f"Author label checksum does not match: {cache}")
                    teacher = prior["source_sha256"]
                    label, conf = contents["label"], contents["confidence"]
                    usable = bool(np.any((label > 0) & (label < 9) & (conf > 0.2)))
                    usability["author"] += 1
                else:
                    teacher = str(contents["teacher_sha256"])
                    usable = bool(contents["usable"])
                if str(contents["schema"]) != SCHEMA:
                    raise ValueError(f"Unsupported schema in {cache}")
                usability["usable" if usable else "empty"] += 1
                usability["no_person"] += int(str(contents["reason"]) == "no_person_detection")
            entries.append({"image": path.name, "source_sha256": teacher, "cache_sha256": digest})
        manifest = {
            "schema": SCHEMA, "part_names": list(PART_NAMES), "mode": "official_compatible",
            "layout": "chw", "source": source, "dataset": group.dataset, "split": group.split,
            "reference": "https://github.com/VlSomers/bpbreid", "maskrcnn_model": D2_CONFIG,
            "maskrcnn_input_limits": list(limits) if limits else None,
            "pifpaf_model": POSE_MODEL.name, "grouping": [list(part) for part in GROUPS],
            "coverage": usability, "entries": entries,
        }
        manifest["signature"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        temporary = manifest_file.with_suffix(".pending")
        temporary.write_text(json.dumps(manifest), encoding="utf-8")
        os.replace(temporary, manifest_file)
        validate_manifest(group.cache)
        print(f"Ready {group.dataset}/{group.split}: {len(entries)} labels {usability}", flush=True)
    return True

def reuse_occluded_eval(plan, limits):
    for group in plan:
        if group.dataset != OCC_DUKE or group.split == "bounding_box_train":
            continue
        for path in group.files:
            source_image = ROOT / DUKE / group.split / path.name
            if not source_image.is_file():
                source_image = ROOT / DUKE / "bounding_box_test" / path.name
            source = cache_path(LABELS / DUKE / source_image.parent.name, source_image)
            target = cache_path(group.cache, path)
            if source.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source, target)
                except FileExistsError:
                    pass
        manifest_group(group, source="labels for byte-identical DukeMTMC-reID crops", limits=limits)

def pilot(teacher, plan, options):
    randomizer = random.Random(20261123)
    files = []
    for dataset in GROUPS_BY_DATASET:
        candidates = [path for group in plan if group.dataset == dataset for path in group.files]
        files.extend(randomizer.sample(candidates, min(8, len(candidates))))
    start = time.monotonic()
    stats = defaultdict(lambda: [0, 0, 0])
    for records in load_inputs(teacher, files, options):
        for path, label, confidence, reason, _ in teacher.batch(records):
            with Image.open(path) as image:
                assert label.shape == confidence.shape == (image.height, image.width)
            assert np.isin(label, list(range(9)) + [255]).all()
            assert np.isfinite(confidence).all()
            counts = stats[path.relative_to(ROOT).parts[0]]
            counts[0] += 1
            counts[1] += int(np.any((label > 0) & (label < 9)))
            counts[2] += int(reason == "no_person_detection")
    print(f"Pilot {teacher.limits} {len(files)} images in {time.monotonic()-start:.2f}s: {dict(stats)}", flush=True)

def run(teacher, plan, options):
    for group in plan:
        if group.dataset == OCC_DUKE:
            continue
        paths = group.files[options.rank::options.ranks]
        pending = [path for path in paths if not cache_path(group.cache, path).is_file()]
        start = time.monotonic()
        print(f"Working {group.dataset}/{group.split} ({len(pending)} pending)", flush=True)
        done = usable = 0
        with ThreadPoolExecutor(max_workers=3) as writer:
            writes = deque()
            for records in load_inputs(teacher, pending, options):
                for path, label, confidence, reason, digest in teacher.batch(records):
                    writes.append(writer.submit(write_cache, cache_path(group.cache, path), label, confidence, reason, digest))
                    if len(writes) > options.batch * 2:
                        usable += writes.popleft().result()
                        done += 1
                        if done % (options.batch * 25) == 0:
                            print(f"{group.dataset}/{group.split} {done}/{len(pending)} usable {usable} rate {done / max(time.monotonic() - start, 0.1):.1f} img/s", flush=True)
            while writes:
                usable += writes.popleft().result()
                done += 1
        if done:
            print(f"{group.dataset}/{group.split} {done}/{len(pending)} usable {usable} rate {done / max(time.monotonic() - start, 0.1):.1f} img/s", flush=True)
        manifest_group(group, source="BPBreID-compatible PifPaf + Mask R-CNN inference", limits=teacher.limits)
        if group.dataset == DUKE:
            reuse_occluded_eval(plan, teacher.limits)
    reuse_occluded_eval(plan, teacher.limits)
    print(f"Finished GPU worker {options.rank}/{options.ranks}", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("reuse", "pilot", "run", "finalize", "status"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--short-edge", type=int, default=0)
    parser.add_argument("--long-edge", type=int, default=0)
    options = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    plan = groups()
    if options.task == "reuse":
        reuse_duke_train(plan)
        return
    if options.task == "status":
        for group in plan:
            file = group.cache / "manifest.json"
            if file.is_file():
                manifest = validate_manifest(group.cache)
                done = len(manifest["entries"])
            else:
                done = sum(cache_path(group.cache, path).is_file() for path in group.files)
            print(f"{group.dataset}/{group.split} {done}/{len(group.files)} {'verified' if file.is_file() else 'pending'}")
        return
    limits = (options.short_edge, options.long_edge) if options.short_edge else (800, 1333)
    if options.task == "finalize":
        reuse_occluded_eval(plan, limits)
        for group in plan:
            if not manifest_group(group, source="BPBreID-compatible PifPaf + Mask R-CNN inference", limits=limits):
                raise RuntimeError(f"Incomplete {group.dataset}/{group.split}")
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher = Teachers(options.short_edge, options.long_edge)
    if options.task == "pilot":
        pilot(teacher, plan, options)
    else:
        run(teacher, plan, options)

if __name__ == "__main__":
    main()
