"""Load a saved Mask R-CNN checkpoint and measure new histology images."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2
import numpy as np
import torch

from .model import build_model, predict_instances
from .measurements import calculate_measurements
from .visualization import overlay_instances


class NucleiPredictor:
    def __init__(
        self,
        checkpoint_path: str | Path = "weights/best_maskrcnn.pth",
        image_size: int = 1024,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        max_detections: int = 300,
        min_prediction_area: int = 8,
        device: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained checkpoint not found: {self.checkpoint_path}. Train in a GPU notebook first; "
                "weights are not included or fabricated."
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        if "model" not in checkpoint:
            raise ValueError(f"Checkpoint has no model state: {self.checkpoint_path}")
        state_dict = checkpoint["model"]
        self.image_size = image_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.min_prediction_area = min_prediction_area
        self.model = build_model(
            pretrained=False,
            min_size=image_size,
            max_size=image_size,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
        ).to(self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        del state_dict
        del checkpoint
        gc.collect()

    def _read_image(self, image_path: str | Path) -> np.ndarray:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read input image: {image_path}")
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    @torch.no_grad()
    def _predict_masks(self, image_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            image_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
        )
        tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().div_(255.0)
        detections = predict_instances(
            self.model,
            tensor,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            min_mask_area=self.min_prediction_area,
        )
        masks = detections["masks"].cpu().numpy()
        if masks.shape[1:] != image_rgb.shape[:2]:
            masks = np.stack(
                [
                    cv2.resize(
                        mask.astype(np.uint8),
                        (image_rgb.shape[1], image_rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    for mask in masks
                ]
            ) if len(masks) else np.zeros((0, *image_rgb.shape[:2]), dtype=bool)
        return masks

    def predict_masks(self, image_path: str | Path) -> np.ndarray:
        """Return only the predicted instance masks (used by held-out evaluation)."""
        return self._predict_masks(self._read_image(image_path))

    @torch.no_grad()
    def predict(self, image_path: str | Path) -> dict[str, object]:
        image_rgb = self._read_image(image_path)
        masks = self._predict_masks(image_rgb)
        measurements: dict[str, object] = dict(calculate_measurements(masks, image_rgb))
        labels = np.zeros(image_rgb.shape[:2], dtype=np.int32)
        for index, mask in enumerate(masks, start=1):
            labels[np.logical_and(mask, labels == 0)] = index
        measurements["visualization"] = overlay_instances(image_rgb, labels)
        return measurements


_DEFAULT_PREDICTOR: NucleiPredictor | None = None


def predict(image_path: str) -> dict[str, object]:
    """Run inference using the project's saved weights (loaded on first call)."""
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = NucleiPredictor()
    return _DEFAULT_PREDICTOR.predict(image_path)
