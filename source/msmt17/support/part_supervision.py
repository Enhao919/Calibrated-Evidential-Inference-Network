"""Report pixel supervision during appearance training."""

import torch


def training_metrics(model, initial_head, part_loss, foreground_pixels, steps):
    classifier = model.head.pixel_classifier.classifier.weight
    delta = float((classifier.detach() - initial_head).abs().max())
    mean = float(part_loss) / steps
    if not math.isfinite(mean) or mean <= 0 or foreground_pixels <= 0 or not math.isfinite(delta) or delta <= 0:
        raise RuntimeError("Eight-part supervision made no valid update to the pixel classifier in this training segment")
    return dict(part_loss=mean, supervised_foreground_pixels=foreground_pixels, pixel_classifier_max_change=delta)
