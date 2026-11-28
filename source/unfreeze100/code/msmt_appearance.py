"""Model setup for supervised appearance adaptation."""

import torch
from torch import nn


INSTANCES = 4


def activate(model):
    model.backbone.eval()
    model.backbone.stages[-1].train()
    model.head.train()
    model.head.msf.eval()
    model.head.pixel_classifier.eval()


def target_modules(model, classes, device):
    head = model.head
    classifiers = (head.global_identity_classifier, head.foreground_identity_classifier,
                   head.concat_parts_identity_classifier)
    for classifier in classifiers:
        classifier.classifier = nn.Linear(classifier.in_dim, classes, bias=False, device=device)
        nn.init.normal_(classifier.classifier.weight, std=.001)
    groups = (model.backbone.stages[-1], head.global_reduce, head.foreground_reduce, head.part_reduce, *classifiers)
    for module in groups:
        module.requires_grad_(True)
    for classifier in classifiers:
        classifier.bn.bias.requires_grad_(False)
    return groups


def batch_loss(model, cfg, cpu_batch, device):
    from occreid.bpbreid_losses import bpbreid_objective

    batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
    batch["views"] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(batch["image"])
    total, _, _, _ = bpbreid_objective(prediction, batch, cfg, 0)
    return total
