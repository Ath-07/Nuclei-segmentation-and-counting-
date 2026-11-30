"""Torchvision Mask R-CNN construction and prediction postprocessing."""

from __future__ import annotations

import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNN_ResNet50_FPN_Weights
from torchvision.ops import nms


def build_model(
    num_classes: int = 2,
    pretrained: bool = True,
    min_size: int = 1024,
    max_size: int = 1024,
    nms_threshold: float = 0.5,
    max_detections: int = 300,
):
    if num_classes != 2:
        raise ValueError("This single-class nuclei project requires exactly two classes.")
    if not 0 <= nms_threshold <= 1:
        raise ValueError("nms_threshold must be in [0, 1].")
    if max_detections <= 0:
        raise ValueError("max_detections must be positive.")
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
        box_nms_thresh=nms_threshold,
        box_detections_per_img=max_detections,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_channels, 256, num_classes)
    return model


@torch.no_grad()
def predict_instances(
    model,
    image: torch.Tensor,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    min_mask_area: int = 8,
) -> dict[str, torch.Tensor]:
    if not 0 <= score_threshold <= 1 or not 0 <= nms_threshold <= 1 or not 0 <= mask_threshold <= 1:
        raise ValueError("Score, NMS, and mask thresholds must be in [0, 1].")
    if min_mask_area < 1:
        raise ValueError("min_mask_area must be positive.")
    model.eval()
    device = next(model.parameters()).device
    output = model([image.to(device)])[0]
    keep = output["scores"] >= score_threshold
    boxes, scores, masks = output["boxes"][keep], output["scores"][keep], output["masks"][keep, 0]
    selected = (
        nms(boxes, scores, nms_threshold)
        if boxes.numel()
        else torch.empty((0,), dtype=torch.int64, device=boxes.device)
    )
    masks = masks[selected] >= mask_threshold
    boxes, scores = boxes[selected], scores[selected]
    valid = masks.flatten(1).sum(1) >= min_mask_area
    return {"masks": masks[valid], "boxes": boxes[valid], "scores": scores[valid]}
