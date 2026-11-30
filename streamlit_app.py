"""Streamlit inference app for the fine-tuned Mask R-CNN nuclei detector.

Run from the project root:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Nuclei Counter", page_icon="🧬", layout="wide")

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "cell_nuclei_quantification"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_ROOT / "weights" / "best_maskrcnn.pth"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

try:
    import torch
    import yaml

    from src.inference import NucleiPredictor
    from src.measurements import calculate_measurements
    from src.preprocessing import estimate_tissue_mask
    from src.visualization import overlay_instances
except ImportError as exc:
    st.error(
        f"Missing dependency: {exc}. Install the app dependencies with "
        "`python -m pip install -r requirements_app.txt` and restart Streamlit."
    )
    st.stop()


@st.cache_data(show_spinner=False)
def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@st.cache_resource(show_spinner=False)
def load_predictor(
    checkpoint_path: str,
    image_size: int,
    score_threshold: float,
    nms_threshold: float,
    max_detections: int,
    min_prediction_area: int,
    device: str,
) -> NucleiPredictor:
    return NucleiPredictor(
        checkpoint_path=checkpoint_path,
        image_size=image_size,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        max_detections=max_detections,
        min_prediction_area=min_prediction_area,
        device=None if device == "auto" else device,
    )


def save_upload(upload) -> tuple[np.ndarray, Path]:
    suffix = Path(upload.name).suffix or ".png"
    with NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(upload.getbuffer())
        temp_path = Path(handle.name)
    image_bgr = cv2.imread(str(temp_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        temp_path.unlink(missing_ok=True)
        raise ValueError("Could not decode the uploaded image.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), temp_path


def masks_to_labels(masks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    labels = np.zeros(shape, dtype=np.int32)
    for index, mask in enumerate(masks, start=1):
        labels[np.logical_and(mask, labels == 0)] = index
    return labels


def instance_table(masks: np.ndarray) -> pd.DataFrame:
    rows = []
    for index, mask in enumerate(masks, start=1):
        ys, xs = np.where(mask)
        if not len(xs):
            continue
        rows.append(
            {
                "instance": index,
                "area_px": int(len(xs)),
                "bbox_x": int(xs.min()),
                "bbox_y": int(ys.min()),
                "bbox_w": int(xs.max() - xs.min() + 1),
                "bbox_h": int(ys.max() - ys.min() + 1),
            }
        )
    return pd.DataFrame(rows)


config = load_config(str(CONFIG_PATH))
data_cfg, model_cfg = config.get("data", {}), config.get("model", {})

st.title("Automated Cell Nuclei Counting")
st.caption(
    "Fine-tuned Mask R-CNN instance segmentation on H&E patches. "
    "Research/educational use only — not a clinical tool."
)

with st.sidebar:
    st.header("Model")
    checkpoint_text = st.text_input("Checkpoint path", str(DEFAULT_CHECKPOINT))
    checkpoint_path = Path(checkpoint_text).expanduser()
    if checkpoint_path.is_file():
        st.caption(f"Checkpoint found ({checkpoint_path.stat().st_size / 1e6:.0f} MB)")
    else:
        st.warning("Checkpoint not found at this path.")

    image_size = st.number_input(
        "Input image side (px)",
        min_value=256,
        max_value=2048,
        value=int(data_cfg.get("image_size", 1024)),
        step=64,
    )
    score_threshold = st.slider(
        "Score threshold",
        0.0,
        1.0,
        float(model_cfg.get("score_threshold", 0.5)),
        0.05,
    )
    nms_threshold = st.slider(
        "NMS IoU threshold",
        0.0,
        1.0,
        float(model_cfg.get("nms_threshold", 0.5)),
        0.05,
    )
    min_prediction_area = st.number_input(
        "Minimum prediction area (px)",
        min_value=1,
        max_value=1000,
        value=int(model_cfg.get("min_prediction_area", 8)),
    )
    max_detections = st.number_input(
        "Maximum detections",
        min_value=1,
        max_value=2000,
        value=int(model_cfg.get("max_detections", 300)),
    )
    device_choice = st.selectbox("Device", options=["auto", "cpu", "cuda"], index=0)
    st.caption(f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")

    st.header("Tissue estimation")
    saturation_threshold = st.number_input(
        "Saturation threshold",
        0,
        255,
        int(data_cfg.get("tissue_saturation_threshold", 12)),
    )
    value_threshold = st.number_input(
        "Near-white value threshold",
        0,
        255,
        int(data_cfg.get("tissue_value_threshold", 235)),
    )
    show_tissue = st.checkbox("Show estimated tissue mask", value=False)

    st.header("Downloaded results")
    comparison_path = DEFAULT_OUTPUT_ROOT / "results" / "evaluation" / "comparison.csv"
    if comparison_path.is_file():
        st.caption(f"Found {comparison_path.relative_to(PROJECT_ROOT)}")
    else:
        st.caption("No evaluation CSV found in cell_nuclei_quantification/results.")

st.subheader("Input image")
uploaded = st.file_uploader(
    "Upload an H&E image patch",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
)
if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, use_container_width=True)

run = st.button("Run inference", type="primary", disabled=uploaded is None)

if run and uploaded is not None:
    if not checkpoint_path.is_file():
        st.error(f"Checkpoint not found: {checkpoint_path}")
        st.stop()
    temp_path: Path | None = None
    try:
        image_rgb, temp_path = save_upload(uploaded)
        with st.spinner("Loading model..."):
            predictor = load_predictor(
                str(checkpoint_path),
                int(image_size),
                float(score_threshold),
                float(nms_threshold),
                int(max_detections),
                int(min_prediction_area),
                device_choice,
            )
        with st.spinner("Segmenting nuclei..."):
            masks = predictor.predict_masks(str(temp_path))
            tissue_mask = estimate_tissue_mask(
                image_rgb, int(saturation_threshold), int(value_threshold)
            )
            measurements = calculate_measurements(masks, image_rgb, tissue_mask)
            labels = masks_to_labels(masks, image_rgb.shape[:2])
            overlay = overlay_instances(image_rgb, labels)

        st.subheader("Results")
        left, right = st.columns(2)
        with left:
            st.image(image_rgb, caption="Original", use_container_width=True)
        with right:
            st.image(overlay, caption="Predicted instances", use_container_width=True)
        if show_tissue:
            st.image(tissue_mask, caption="Estimated tissue area", use_container_width=True)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Nuclei count", int(measurements["nuclei_count"]))
        m2.metric("Nuclei union area (px)", int(measurements["total_nuclei_area_pixels"]))
        m3.metric("Tissue area (px)", int(measurements["tissue_area_pixels"]))
        m4.metric(
            "Nuclei area (%)",
            f"{float(measurements['nuclei_area_percentage']):.3f}",
        )
        m5.metric(
            "Density /M tissue px",
            f"{float(measurements['nuclei_density_per_million_tissue_pixels']):.1f}",
        )

        with st.expander("Per-instance measurements"):
            details = instance_table(masks)
            if details.empty:
                st.write("No nuclei detected with the current thresholds.")
            else:
                st.dataframe(details, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download per-instance CSV",
                    details.to_csv(index=False).encode("utf-8"),
                    file_name="nuclei_instances.csv",
                    mime="text/csv",
                )

        with st.expander("How these numbers are defined"):
            st.markdown(
                "- **Count** = number of non-empty predicted instance masks.\n"
                "- **Union area** = pixels covered by at least one nucleus (overlaps are not double counted).\n"
                "- **Area %** = union area / estimated tissue pixels.\n"
                "- **Density** = nuclei per million tissue pixels; physical cells/mm² would require "
                "calibrated pixel spacing, which is not assumed here."
            )
    except Exception as exc:
        st.error(f"Inference failed: {type(exc).__name__}: {exc}")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

with st.expander("Held-out performance of this checkpoint"):
    if comparison_path.is_file():
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    else:
        st.info("No comparison.csv found under cell_nuclei_quantification/results/evaluation.")

st.caption(
    "Model outputs are image-analysis aids. Tissue masks are heuristic and pale tissue or "
    "artifacts can be misclassified. No clinical claim is made."
)
