"""Model setup for supervised appearance adaptation."""

from torch import nn


def activate(model):
    model.backbone.eval()
    model.backbone.stages[-1].train()
    model.head.train()
    model.head.msf.eval()
    parser = model.head.pixel_classifier
    parser.train(any(parameter.requires_grad for parameter in parser.parameters()))


def target_modules(model, classes, device, *, train_part_head=False):
    head = model.head
    classifiers = (head.global_identity_classifier, head.foreground_identity_classifier,
                   head.concat_parts_identity_classifier)
    for classifier in classifiers:
        classifier.classifier = nn.Linear(classifier.in_dim, classes, bias=False, device=device)
        nn.init.normal_(classifier.classifier.weight, std=.001)
    groups = (model.backbone.stages[-1], head.global_reduce, head.foreground_reduce, head.part_reduce, *classifiers)
    if train_part_head:
        groups += (head.pixel_classifier,)
    for module in groups:
        module.requires_grad_(True)
    for classifier in classifiers:
        classifier.bn.bias.requires_grad_(False)
    return groups
