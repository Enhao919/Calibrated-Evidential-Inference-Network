"""Packed Market train masks and native-feature supervision for SOLIDER."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.distributed.nn.functional import all_gather
from torchvision.transforms.functional import to_tensor


AUTHOR_SHA256 = "a102e72da88dda5bcec134b3c6ffea265bfb9996cb0c009ab9d8a27744af88e0"


class PackedTrainingDataset(torch.utils.data.Dataset):
    """Read the exact original-resolution masks without duplicating the cache on disk."""

    def __init__(self, rows, image_size, pack):
        from occreid.vei_labels import PART_NAMES, SCHEMA

        self.rows, self.height, self.width = rows, *image_size
        receipt = json.loads(pack.with_suffix(".json").read_bytes())
        self.label_sha256 = sha256(pack.read_bytes()).hexdigest()
        if receipt["sha256"] != self.label_sha256 or receipt["training_images"] != 12936:
            raise ValueError("The packed labels differ from the verified Market training cache")
        with np.load(pack, allow_pickle=False) as data:
            if str(data["schema"]) != SCHEMA or list(data["part_names"]) != list(PART_NAMES):
                raise ValueError("Packed labels use the wrong body-part vocabulary")
            self.shapes, self.offsets, self.masks = (data[key] for key in ("shapes", "offsets", "masks"))
            by_name = {str(name): i for i, name in enumerate(data["names"].tolist())}
        if len(by_name) != 12936 or len(self.offsets) != 12937 or self.offsets[-1] != len(self.masks):
            raise ValueError("The packed Market image index is incomplete")
        self.indices = [by_name[Path(row.path).name] for row in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from occreid.vei_labels import flip_eight

        row, slot = self.rows[index], self.indices[index]
        with Image.open(row.path) as source:
            image = source.convert("RGB")
        height, width = self.shapes[slot]
        if image.size != (width, height):
            raise ValueError(f"Image and label dimensions differ for {Path(row.path).name}")
        mask = self.masks[self.offsets[slot]:self.offsets[slot+1]].reshape(height, width)
        image = image.resize((self.width, self.height), Image.Resampling.BICUBIC)
        label = Image.fromarray(mask).resize((self.width, self.height), Image.Resampling.NEAREST)
        image = ImageOps.expand(image, 10, fill=(128, 128, 128))
        label = ImageOps.expand(label, 10, fill=255)
        top, left = torch.randint(21, (2,)).tolist()
        box = (left, top, left+self.width, top+self.height)
        pixels = to_tensor(image.crop(box))
        labels = torch.from_numpy(np.array(label.crop(box), dtype=np.int64))
        if torch.rand(()) < .5:
            pixels, labels = pixels.flip(-1), flip_eight(labels)
        return {"image": pixels, "label": labels, "confidence": labels.ne(255).float(),
                "pid": row.pid, "cam": row.cam, "source": row.source}


def load_author_backbone(path, digest):
    if digest(path) != AUTHOR_SHA256:
        raise ValueError("The SOLIDER anchor must be the verified author Market checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu")
    values = {key.removeprefix("module.").removeprefix("base."): value
              for key, value in state.get("state_dict", state).items()
              if key.removeprefix("module.").startswith("base.")}
    if len(values) != 373:
        raise ValueError("The author checkpoint is missing native Swin-B tensors")
    return values


class NativeStudent(torch.nn.Module):
    """Expose the raw backbone features through DDP's forward."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        features, stages = self.model.backbone(images)
        return features, self.model.head(features, stages)


def gather_rows(rows):
    rows = rows.contiguous()
    if rows.requires_grad:
        return torch.cat(all_gather(rows), dim=0)
    result = rows.new_empty((len(rows) * dist.get_world_size(), *rows.shape[1:]))
    dist.all_gather_into_tensor(result, rows)
    return result


def preserved_batch_loss(model, teacher, weight, cfg, cpu_batch, device, *, distributed=False):
    from occreid.bpbreid_losses import bpbreid_objective

    batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
    batch["views"] = 1
    images = (batch["image"] - .5) / .5
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if distributed:
            features, output = model(images)
        else:
            features, stages = model.backbone(images)
            output = model.head(features, stages)
        with torch.no_grad():
            target, _ = teacher(images)
    if distributed:
        # Each rank uses the same global triplet and pixel denominators.
        # Gradient reduction in gather_rows and DDP restores the single-loss scale.
        resolution = output["segmentation"].shape[-2:]
        labels = F.interpolate(batch["label"][:, None].float(), size=resolution, mode="nearest")[:, 0]
        confidence = F.interpolate(batch["confidence"][:, None], size=resolution, mode="bilinear",
                                   align_corners=False)[:, 0]
        batch = dict(views=1, pid=gather_rows(batch["pid"]), source=gather_rows(batch["source"]),
                     label=gather_rows(labels), confidence=gather_rows(confidence))
        output = {key: gather_rows(output[key]) for key in
                  ("global_logits", "foreground_logits", "concat_logits",
                   "parts", "visibility", "segmentation", "global")}
    supervised, components, _, _ = bpbreid_objective(output, batch, cfg, 0)
    consistency = (1-torch.nn.functional.cosine_similarity(features.float(), target.float())).mean()
    return supervised + weight*consistency, components["segmentation"].detach(), consistency.detach()
