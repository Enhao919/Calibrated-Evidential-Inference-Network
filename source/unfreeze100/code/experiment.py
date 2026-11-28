"""Train the appearance stage with the registered AdamW schedule."""

from copy import deepcopy
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from audit_storage import save_under_budget
from msmt_appearance import INSTANCES, activate, batch_loss, target_modules
from msmt_data import SEED, write_json
from reid3d.storage import sha256 as digest


JOBS = {
    "market-all": ("market", "all", 1e-5, 1e-5),
    "duke-all": ("occluded-duke", "all", 2.5e-6, 1e-5),
    "pduke-all": ("p-duke", "all", 2e-5, 2e-5),
}
COUNTS = {"market": (12936, 751), "occluded-duke": (15618, 702), "p-duke": (12927, 665)}
HEAD_LR = 1.6e-4


def partition(data_root, dataset, time_index):
    from reid3d.protocol import read_dataset

    if dataset == "p-duke":
        from pduke import training_split

        rows, classes = training_split(data_root, time_index)
    else:
        data = read_dataset(dataset, data_root)
        rows, classes = data["train"], data["num_classes"]
    if (len(rows), classes) != COUNTS[dataset]:
        raise ValueError(f"Unexpected official training partition in {dataset}")
    return rows, classes


def update_counts(model, source, mode, author=None):
    initial = torch.load(source, weights_only=False, map_location="cpu", mmap=True)["model"]
    parameters = dict(model.named_parameters())
    counts = {}
    for stage in range(4):
        names = [name for name in parameters if name.startswith(f"backbone.stages.{stage}.")]
        if not names:
            raise ValueError(f"Missing SOLIDER stage {stage}")
        changed = sum(not torch.equal(parameters[name].detach().cpu(),
                                      initial[name] if author is None else author[name.removeprefix("backbone.")])
                      for name in names)
        should_update = mode == "all" or stage == 3
        if should_update != (changed > 0):
            raise ValueError(f"Unexpected weight changes in SOLIDER stage {stage}")
        counts[str(stage)] = dict(parameter_tensors=len(names), changed_tensors=changed)
    return counts


def training(args, source):
    from occreid.data import IdentityBatchSampler, ReIDDataset, seed_worker
    from occreid.engine import seed_everything
    from reid3d.appearance import load_appearance
    from reid3d.protocol import fingerprint

    dataset, mode, early_lr, last_lr = JOBS[args.job]
    source_sha = digest(source)
    work = args.root / "shared_train" / args.job
    work.mkdir(parents=True, exist_ok=True)
    latest = work / "last.pt"
    rows, people = partition(args.data, dataset, args.time_index)
    cuda = torch.device("cuda", 0)
    torch.cuda.set_device(cuda)
    seed_everything(SEED)
    model, cfg = load_appearance(source, cuda, batch_size=384, workers=args.workers)
    author, teacher = None, None
    if args.author_backbone is not None:
        from repaired_appearance import load_author_backbone, preserved_batch_loss

        author = load_author_backbone(args.author_backbone, digest)
        model.backbone.load_state_dict(author, strict=True)
        teacher = deepcopy(model.backbone).eval().requires_grad_(False)
    classifiers = (model.head.global_identity_classifier, model.head.foreground_identity_classifier,
                   model.head.concat_parts_identity_classifier)
    saved_ids = [head.classifier.weight.detach().clone() for head in classifiers] if dataset != "p-duke" else []
    if saved_ids and cfg["num_classes"] != people:
        raise ValueError("The archived identity mapping differs")
    groups = target_modules(model, people, cuda)
    with torch.no_grad():
        for head, weight in zip(classifiers, saved_ids):
            head.classifier.weight.copy_(weight)
    parsing = None
    if args.part_label_root is not None:
        from occreid.vei_labels import audit_vei_labels

        parsing = audit_vei_labels(rows, args.part_label_root)
        if parsing["missing"] or parsing["usable_fraction"] < cfg["min_label_usable_fraction"]:
            raise ValueError("Body-part labels failed the baseline's Market/Duke training coverage check")
        cfg["label_signature"] = parsing["label_signature"]
        print("PARSING " + json.dumps(parsing), flush=True)
    train_rows = ReIDDataset(rows, cfg["image_size"], training=True, label_root=args.part_label_root, parts=8)
    if parsing is not None and cfg["loss_weights"]["segmentation"] <= 0:
        raise ValueError("The configured parser has no supervised loss weight")
    if args.train_part_parsing:
        for module in (model.head.msf, model.head.pixel_classifier):
            module.requires_grad_(True)
        groups += (model.head.msf, model.head.pixel_classifier)
    last = list(groups[0].parameters())
    head = [param for layer in groups[1:] for param in layer.parameters() if param.requires_grad]
    rates = [dict(params=last, lr=last_lr), dict(params=head, lr=HEAD_LR)]
    if mode == "all":
        model.backbone.requires_grad_(True)
        last_ids = {id(param) for param in last}
        early = [param for param in model.backbone.parameters() if id(param) not in last_ids]
        rates.insert(0, dict(params=early, lr=early_lr))
    active = [p for p in model.parameters() if p.requires_grad]
    if {id(p) for p in active} != {id(p) for group in rates for p in group["params"]}:
        raise ValueError("Optimizer coverage differs from the selected training mode")
    optimizer = torch.optim.AdamW(rates, fused=True, weight_decay=1e-4)
    base_rates = [group["lr"] for group in optimizer.param_groups]
    cfg.update(num_classes=people, workers=args.workers, seed=SEED, batch_size=args.batch, instances=INSTANCES)
    sampler = IdentityBatchSampler(rows, args.batch, INSTANCES, SEED)
    generator = torch.Generator()
    loader = DataLoader(train_rows,
                        batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        worker_init_fn=seed_worker, generator=generator)
    specification = dict(job=args.job, dataset=dataset, backbone=mode, initial_sha256=source_sha,
                         training_sha256=fingerprint(rows), images=len(rows), identities=people,
                         batch=args.batch, seed=SEED, workers=args.workers, early_lr=early_lr if mode=="all" else 0.,
                         last_lr=last_lr, head_lr=HEAD_LR, cosine_epochs=100, final_lr_fraction=.15)
    if parsing is not None:
        specification["part_parsing"] = {"label_signature": parsing["label_signature"],
                                         "train_msf_and_pixel_classifier": args.train_part_parsing}
    if author is not None:
        from repaired_appearance import AUTHOR_SHA256

        specification["native_feature_anchor"] = {"author_sha256": AUTHOR_SHA256, "weight": args.native_consistency}
    if args.checkpoint_period != 5:
        specification["checkpoint_period"] = args.checkpoint_period
    history = []
    if latest.is_file():
        resumed = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
        if resumed["specification"] != specification:
            raise ValueError("Saved checkpoint uses different data or a different training setup")
        model.load_state_dict(resumed["model"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        history = resumed["history"]
        del resumed
    updates = history[-1]["updates"] if history else 0
    end_epoch = args.stop_after_epoch if args.stop_after_epoch is not None else args.epochs
    if len(history) > end_epoch:
        raise ValueError("The saved checkpoint is later than the requested stopping epoch")
    print("TRAIN " + json.dumps(dict(specification, start_epoch=len(history)+1,
                                     target_epoch=args.epochs, stop_epoch=end_epoch,
                                     cpus=sorted(os.sched_getaffinity(0)), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))),
          flush=True)
    for epoch in range(len(history)+1, end_epoch+1):
        started = time.monotonic()
        seed_everything(SEED+101*epoch)
        generator.manual_seed(SEED+101*epoch)
        sampler.set_epoch(epoch)
        activate(model)
        if args.train_part_parsing:
            model.head.msf.train()
            model.head.pixel_classifier.train()
        position = min(1., (epoch-1)/99.)
        rate = .15 + .85 * (1. + math.cos(math.pi*position)) / 2.
        for value, group in zip(base_rates, optimizer.param_groups, strict=True):
            group["lr"] = value*rate
        torch.cuda.reset_peak_memory_stats(cuda)
        total = torch.zeros((), device=cuda)
        if author is not None:
            parsing_total = torch.zeros_like(total)
            native_total = torch.zeros_like(total)
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            if author is None:
                loss = batch_loss(model, cfg, batch, cuda)
            else:
                loss, supervised, native = preserved_batch_loss(model, teacher, args.native_consistency, cfg, batch, cuda)
                parsing_total += supervised
                native_total += native
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active, 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += loss.detach()
            if step % 50 == 0 or step == len(loader):
                print(f"Epoch {epoch} {step}/{len(loader)} updates {updates} loss {float(total)/step:.5f}",
                      flush=True)
        if updates != math.ceil(len(rows)/args.batch)*epoch:
            raise ValueError("An epoch did not complete the expected updates")
        row = dict(epoch=epoch, updates=updates, loss=float(total)/len(loader), seconds=time.monotonic()-started,
                   lr_fraction=rate, peak_gpu_gib=torch.cuda.max_memory_reserved(cuda)/1024**3)
        if author is not None:
            row.update(parsing_loss=float(parsing_total)/len(loader), native_consistency=float(native_total)/len(loader))
        history.append(row)
        if epoch % args.checkpoint_period == 0 or epoch == end_epoch:
            save_under_budget(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                          config=cfg, specification=specification, history=history), args.root)
        write_json(work/"training_history.json", dict(specification=specification, history=history))
        print("EPOCH " + json.dumps(row), flush=True)
    if len(history) != end_epoch:
        raise ValueError("Unexpected stopping epoch")
    result = dict(specification=specification, history=history, epochs=len(history), target_epochs=args.epochs, updates=updates,
                  stages=update_counts(model, source, mode, author), checkpoint_sha256=digest(latest),
                  checkpoint_bytes=latest.stat().st_size)
    write_json(work/"final_info.json", result)
    status = "COMPLETE" if end_epoch == args.epochs else "PAUSED"
    print(status + " " + json.dumps({k:v for k,v in result.items() if k!="history"}), flush=True)

