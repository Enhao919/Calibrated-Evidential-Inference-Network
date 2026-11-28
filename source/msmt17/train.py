"""Train one full, eight-part-supervised MSMT17 V1 appearance model."""
import argparse
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import random
import torch
from torch.utils.data import DataLoader

from inputs import (AUTHOR, BASELINE, BATCH, DATASETS, GPU_UUID, INIT, INITIALIZATION, MODEL, PROFILE, RECIPE, ROOT, PROJECT,
                    CachedParts, init_sha, partition, read_json, sha256, source_sha, write_json)
from msmt_appearance import activate, target_modules
from occreid.bpbreid_losses import bpbreid_objective
from occreid.config import load_config
from occreid.data import IdentityBatchSampler, seed_worker
from occreid.engine import seed_everything
from occreid.model import build_model
from occreid.vei_augment import make_vei_views
from part_supervision import training_metrics
from reid3d.appearance import load_appearance
from repaired_appearance import load_author_backbone


CONFIG = ROOT / 'configuration.json'
MIB = 1024**2
GIB = 1024**3
RESERVE = 1150 * MIB


def device_setup():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly the configured GPU must be visible")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    if (str(properties.uuid).removeprefix("GPU-") != GPU_UUID.removeprefix("GPU-")
            or properties.total_memory < 23 * GIB or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("The configured GPU must support native BF16 and the fixed training batch")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return device


def student(split, device):
    seed_everything(RECIPE["seed"])
    cfg = load_config(BASELINE / "configs/bpbreid_solider_msf.yaml", {
        "num_classes": split.identities,
        "pretrained": str(INIT),
        "data_root": str(split.root),
        "output_dir": str(ROOT / "runs" / split.dataset),
        "test_batch_size": 96,
        "seed": RECIPE["seed"],
        "precision": RECIPE["precision"],
        "workers": RECIPE["workers"],
        "instances": RECIPE["instances"],
        "flip_test": False,
        "optimizer": "adamw",
        "backbone_lr": RECIPE["backbone_lr"],
        "head_lr": RECIPE["head_lr"],
        "weight_decay": RECIPE["weight_decay"],
        "epochs": RECIPE["schedule_epochs"],
        "warmup_epochs": 0,
        "min_lr_ratio": RECIPE["final_lr_fraction"],
    })
    if PROFILE == 'erase':
        cfg.update(view_layout='single', single_erase_probability=RECIPE['synchronized_single_erase_probability'])
    teacher = None
    if PROFILE == 'anchor':
        initial = torch.load(INIT, map_location='cpu', weights_only=True, mmap=True)
        model, source_cfg = load_appearance(initial, device, workers=RECIPE['workers'])
        del initial
        for name in ('image_size', 'feature_dim', 'semantic_weight', 'drop_path', 'checkpointing'):
            cfg[name] = source_cfg[name]
        teacher = deepcopy(model.backbone).eval().requires_grad_(False)
        teacher.load_state_dict(load_author_backbone(AUTHOR, sha256), strict=True)
        target_modules(model, split.identities, device, train_part_head=True)
        model.head.msf.requires_grad_(True)
    else:
        model = build_model(cfg, pretrained=INIT).to(device)
        if not model.pretrained_report or not model.pretrained_report["strict"]:
            raise ValueError("Expected strict SOLIDER initialization of the backbone")
    cfg["loss_weights"]["segmentation"] = RECIPE["part_weight"]
    model.backbone.requires_grad_(True)
    backbone = list(model.backbone.parameters())
    head = [parameter for parameter in model.head.parameters() if parameter.requires_grad]
    active = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if len(active) != len(backbone) + len(head) or {id(p) for p in active} != {id(p) for p in backbone + head}:
        raise ValueError("Optimizer omitted a trainable backbone or head parameter")
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=RECIPE["backbone_lr"]),
                                   dict(params=head, lr=RECIPE["head_lr"])],
                                  fused=True, weight_decay=RECIPE["weight_decay"])
    return model, teacher, cfg, optimizer, active


def training_mode(model):
    if PROFILE == 'anchor':
        activate(model)
        model.head.msf.train()
        model.head.pixel_classifier.train()
    else:
        model.train()


def batch_loss(model, teacher, cfg, cpu_batch, device):
    batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
    if PROFILE == 'erase':
        images, batch, _ = make_vei_views(batch, cfg, 0)
    else:
        batch['views'] = 1
        images = batch['image']
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if teacher is None:
            prediction = model(images)
        else:
            normalized = (images - .5) / .5
            features, stages = model.backbone(normalized)
            prediction = model.head(features, stages)
            with torch.no_grad():
                reference, _ = teacher(normalized)
    loss, components, _, stats = bpbreid_objective(prediction, batch, cfg, 0)
    consistency = None
    if teacher is not None:
        consistency = (1 - torch.nn.functional.cosine_similarity(features.float(), reference.float())).mean()
        loss = loss + RECIPE['anchor_weight'] * consistency
    return loss, components, stats, consistency


def memory_probe(model, teacher, cfg, optimizer, active, device, batch):
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    height, width = cfg["image_size"]
    views = RECIPE["instances"]
    samples = dict(image=torch.rand(batch, 3, height, width, device=device),
                   pid=torch.arange(batch//views, device=device).repeat_interleave(views),
                   source=torch.arange(batch, device=device),
                   label=torch.randint(9, (batch, height, width), device=device),
                   confidence=torch.ones(batch, height, width, device=device))
    # The capacity process has its own model. Include consecutive AdamW updates
    # so the second backward is measured with real optimizer allocations live.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss, components, stats, consistency = batch_loss(model, teacher, cfg, samples, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(active, 5., error_if_nonfinite=True)
        optimizer.step()
        del loss, components, stats, consistency
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_reserved(device)


def configure(device):
    if CONFIG.exists():
        raise FileExistsError("The single MSMT17 experiment configuration is already locked")
    initialization = init_sha()
    data = read_json(PROJECT / "evidence/data_audit.json")
    split = partition()
    model, teacher, cfg, optimizer, active = student(split, device)
    training_mode(model)
    total = torch.cuda.get_device_properties(device).total_memory
    free, _ = torch.cuda.mem_get_info(device)
    budget = free + torch.cuda.memory_reserved(device) - RESERVE
    try:
        reserved = memory_probe(model, teacher, cfg, optimizer, active, device, BATCH)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(f'The GPU cannot fit the requested MSMT17 batch of {BATCH}') from error
    if reserved > budget:
        raise ValueError(f'The requested MSMT17 batch of {BATCH} exceeds the GPU memory budget')
    optimizer.zero_grad(set_to_none=True)
    calls = [dict(batch=BATCH, peak_reserved_bytes=reserved, accepted=True)]
    selected = BATCH
    locked = dict(recipe=RECIPE, batch=selected, gpu_uuid=GPU_UUID, torch=torch.__version__,
                  available_before_probe=free, total_gpu_bytes=total, selected_probe_reserved=reserved,
                  capacity_checks=calls, appearance_source_sha256=source_sha(), initialization_sha256=initialization,
                  initialization_epoch=0, initialization_mode=INITIALIZATION,
                  inputs_sha256=sha256(PROJECT / "evidence/data_audit.json"), dataset=data['dataset'],
                  parsing_exclusion_sha256=sha256(PROJECT / 'evidence/fit_parsing_exclusions.json'),
                  allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'), capacity_probe_updates=3,
                  split_sha256=data['split_sha256'], label_signature=data['label_signature'])
    write_json(CONFIG, locked)
    print("MSMT_LOCKED_BATCH", selected, "peak reserved GiB", round(reserved / GIB, 3), flush=True)


def checkpoint_paths(dataset):
    work = ROOT / "runs" / dataset
    return work, work / "last.pt", work / "last.json"


def track_sample_parameters(model):
    return {
        **{f"swin_stage_{stage+1}": list(layer.parameters())
           for stage, layer in enumerate(model.backbone.stages)},
        "identity_head": [model.head.global_identity_classifier.classifier.weight],
        "foreground_identity_head": [model.head.foreground_identity_classifier.classifier.weight],
        "concat_identity_head": [model.head.concat_parts_identity_classifier.classifier.weight],
        "part_classifier": [model.head.pixel_classifier.classifier.weight],
        "multiscale_fusion": list(model.head.msf.parameters()),
    }


def scheduler_state(epoch, optimizer):
    floor = RECIPE["final_lr_fraction"]
    scale = floor + (1 - floor) * (1 + math.cos(math.pi * min((epoch - 1) / (RECIPE["schedule_epochs"] - 1), 1))) / 2
    expected = [RECIPE[key] * scale for key in ("backbone_lr", "head_lr")]
    if [group["lr"] for group in optimizer.param_groups] != expected:
        raise ValueError("Restored optimizer learning rate diverged from the fixed cosine schedule")
    return dict(epoch=epoch, schedule_epochs=RECIPE["schedule_epochs"], floor=floor,
                learning_rates=[group["lr"] for group in optimizer.param_groups])


def snapshot_rng(generator, device):
    algorithm, key, position, has_gaussian, cached_gaussian = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, key.astype(np.int64).tolist(), position,
                                                has_gaussian, cached_gaussian),
                torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state(device),
                loader=generator.get_state())


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    algorithm, key, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state((algorithm, np.array(key, dtype=np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device)
    generator.set_state(state["loader"])


def train(dataset, through, device):
    common = read_json(CONFIG)
    if common['allocator'] != os.environ.get('PYTORCH_CUDA_ALLOC_CONF'):
        raise ValueError('Training allocator must match the consecutive-step capacity probe')
    if (common["recipe"], common["appearance_source_sha256"], common["inputs_sha256"], common["initialization_mode"],
            common["initialization_sha256"], common["initialization_epoch"]) != (
            RECIPE, source_sha(), sha256(PROJECT / "evidence/data_audit.json"), INITIALIZATION, init_sha(), 0):
        raise ValueError("The fixed recipe, initialization, or input evidence changed")
    split = partition(dataset)
    model, teacher, cfg, optimizer, active = student(split, device)
    data = CachedParts(split, cfg["image_size"])
    if (split.signature, data.signature) != (common["split_sha256"], common["label_signature"]):
        raise ValueError("The audited training identities or eight-part labels changed")
    if data.parsing_exclusion_sha256 != common['parsing_exclusion_sha256']:
        raise ValueError('The list of no-foreground training crops changed')
    if common['batch'] != BATCH:
        raise ValueError('Resume MSMT17 with the original training batch size')
    cfg.update(batch_size=common["batch"], label_signature=data.signature,
               validation_signature=split.signature, validation_fraction=.2)
    spec = dict(dataset=dataset, experiment=MODEL.key, config_sha256=sha256(CONFIG), backbone="all",
                label_signature=data.signature, train_pixel_classifier=True,
                train_images=len(split.train), train_identities=split.identities,
                initialization_mode=INITIALIZATION, initialization_sha256=init_sha(),
                identity_losses=['global_ce', 'foreground_ce', 'concat_ce', 'local_triplet'],
                parsing_exclusion_count=data.parsing_exclusion_count,
                parsing_exclusion_sha256=data.parsing_exclusion_sha256,
                segmentation_weight=RECIPE['part_weight'])
    work, last, receipt = checkpoint_paths(dataset)
    work.mkdir(parents=True, exist_ok=True)
    history, updates, resume_rng = [], 0, None
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True, mmap=True)
        if state["specification"] != spec:
            raise ValueError("The checkpoint uses a different MSMT17 run, labels, or recipe")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history, updates = state["history"], state["updates"]
        saved_schedule = state["scheduler"]
        if saved_schedule != scheduler_state(len(history), optimizer):
            raise ValueError("The restored optimizer LR does not match the epoch and cosine schedule")
        if state["amp"] != dict(precision=RECIPE["precision"], scaler=None):
            raise ValueError("The saved mixed-precision state differs from the fixed BF16 recipe")
        resume_rng = state["rng"]
        del state
        print("RESUME", dataset, "epoch", len(history), "optimizer updates", updates, flush=True)
    else:
        print("MSMT_NEW_TRAINING", MODEL.key, json.dumps(dict(initialization=INITIALIZATION, sha256=init_sha(),
              start_epoch=1, start_updates=0, classes=split.identities, part_outputs=9, batch=common["batch"])),
              flush=True)
    if through < len(history):
        raise ValueError("Refusing to run a completed training epoch again")
    sampler = IdentityBatchSampler(split.train, common["batch"], RECIPE["instances"], RECIPE["seed"])
    generator = torch.Generator()
    if resume_rng is not None:
        restore_rng(resume_rng, generator, device)
    loader = DataLoader(data, batch_sampler=sampler, num_workers=RECIPE["workers"], pin_memory=True,
                        generator=generator, worker_init_fn=seed_worker)
    for epoch in range(len(history) + 1, through + 1):
        seed = RECIPE["seed"] + 101 * epoch
        seed_everything(seed)
        generator.manual_seed(seed)
        sampler.set_epoch(epoch)
        training_mode(model)
        floor = RECIPE["final_lr_fraction"]
        scale = floor + (1 - floor) * (1 + math.cos(math.pi * min((epoch-1) / (RECIPE["schedule_epochs"]-1), 1))) / 2
        for group, key in zip(optimizer.param_groups, ("backbone_lr", "head_lr"), strict=True):
            group["lr"] = RECIPE[key] * scale
        initial_head = model.head.pixel_classifier.classifier.weight.detach().clone()
        loss_sum = torch.zeros((), device=device)
        part_sum = torch.zeros_like(loss_sum)
        consistency_sum = torch.zeros_like(loss_sum)
        foreground = 0
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        update_proof = history[0].get("first_update") if history else None
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss, components, stats, consistency = batch_loss(model, teacher, cfg, batch, device)
            parsing = components['segmentation'].detach()
            pixels = stats['foreground_pixels']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active, 5., error_if_nonfinite=True)
            if updates == 0:
                watched = {name: next(p for p in params if p.grad is not None and torch.any(p.grad != 0))
                           for name, params in track_sample_parameters(model).items()}
                before = {name: value.detach().clone() for name, value in watched.items()}
            optimizer.step()
            if updates == 0:
                update_proof = {name: float((value.detach() - before[name]).abs().max())
                                for name, value in watched.items()}
                if any(not math.isfinite(delta) or delta <= 0 for delta in update_proof.values()):
                    raise ValueError("A stage, identity classifier, or pixel classifier did not update")
                identity_losses = {key: float(components[key].detach()) for key in spec['identity_losses']}
                if (pixels <= 0 or stats['local_valid_anchors'] <= 0 or float(parsing) <= 0
                        or any(not math.isfinite(value) or value <= 0 for key, value in identity_losses.items()
                               if key.endswith('_ce'))):
                    raise ValueError('The first MSMT17 update did not use the required identity and pixel labels')
                first_update = dict(updates=update_proof, part_loss=float(parsing), supervised_pixels=pixels,
                                    identity_losses=identity_losses, local_valid_anchors=stats['local_valid_anchors'],
                                    batch=common['batch'])
                write_json(ROOT / 'first_update.json', first_update)
                print("MSMT_FIRST_UPDATE", MODEL.key, json.dumps(first_update), flush=True)
            updates += 1
            loss_sum += loss.detach()
            part_sum += parsing
            if consistency is not None:
                consistency_sum += consistency.detach()
            foreground += pixels
            del loss, components, stats, consistency, parsing, batch
            if step == 1 or step % 20 == 0 or step == len(loader):
                print(f"TRAIN {MODEL.key} epoch {epoch} batch {step}/{len(loader)} updates {updates} "
                      f"loss {float(loss_sum)/step:.5f} part {float(part_sum)/step:.5f} "
                      f"reserved {torch.cuda.max_memory_reserved(device)/GIB:.2f} GiB", flush=True)
        if updates != len(loader) * epoch:
            raise ValueError("Optimizer update count differs from the fixed PK schedule")
        record = dict(epoch=epoch, updates=updates, loss=float(loss_sum)/len(loader), lr_scale=scale,
                      consistency_loss=float(consistency_sum)/len(loader) if teacher is not None else None,
                      seconds=time.monotonic()-started, gpu_reserved_gib=torch.cuda.max_memory_reserved(device)/GIB,
                      **training_metrics(model, initial_head, part_sum, foreground, len(loader)))
        if epoch == 1:
            record["first_update"] = update_proof
        history.append(record)
        print("MSMT_EPOCH", MODEL.key, json.dumps(record), flush=True)
        if epoch % 5 == 0 or epoch == through:
            save_checkpoint(last, dict(model=model.state_dict(), config=cfg, optimizer=optimizer.state_dict(),
                                         specification=spec, history=history, updates=updates,
                                         scheduler=scheduler_state(epoch, optimizer),
                                         rng=snapshot_rng(generator, device),
                                         amp=dict(precision=RECIPE["precision"], scaler=None)))
            write_json(receipt, dict(epoch=epoch, updates=updates, checkpoint_sha256=sha256(last), specification=spec))
            write_json(work / "training_history.json", history)
    if not receipt.is_file() or read_json(receipt)["epoch"] != through:
        # Recovery for an interruption after publishing the native checkpoint but before its small receipt.
        if not history or history[-1]["epoch"] != through or not last.is_file():
            raise ValueError("The requested endpoint has no training checkpoint")
        write_json(receipt, dict(epoch=through, updates=updates, checkpoint_sha256=sha256(last), specification=spec))
        write_json(work / "training_history.json", history)


def save_checkpoint(path, state):
    pending = path.with_suffix('.pending.pt')
    try:
        torch.save(state, pending)
        with pending.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("configure", "train"))
    parser.add_argument("--dataset", choices=DATASETS, default='msmt17')
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    device = device_setup()
    if args.action == "configure":
        configure(device)
    else:
        if args.through is None or not 1 <= args.through <= 200:
            parser.error("Training requires its dataset and desired end epoch")
        train(args.dataset, args.through, device)


if __name__ == "__main__":
    main()

