"""Streamlit inference app for the fine-tuned Mask R-CNN nuclei detector.

Model files are downloaded from the public Hugging Face model repo
``Athshetwe/nuclei-maskrcnn`` and cached by Streamlit/HF Hub.

Run locally from the project root:

    python -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Nuclei counter", page_icon="🧬", layout="wide")

DEFAULT_HF_MODEL_REPO = "Athshetwe/nuclei-maskrcnn"
CONFIG_FILENAME = "config.yaml"
WEIGHTS_FILENAME = "best_maskrcnn.pth"

try:
    import torch
    import yaml
    from huggingface_hub import hf_hub_download

    from src.inference import NucleiPredictor
    from src.measurements import calculate_measurements
    from src.preprocessing import estimate_tissue_mask
    from src.visualization import overlay_instances
except ImportError as exc:
    st.error(
        f"Missing dependency: {exc}. Install the app dependencies with "
        "`python -m pip install -r requirements.txt` and restart Streamlit."
    )
    st.stop()


def get_setting(name: str, default: str | None = None) -> str | None:
    """Prefer Streamlit secrets, then environment variables, then a default."""
    try:
        secret_value = st.secrets.get(name)
    except Exception:
        secret_value = None
    value = secret_value or os.environ.get(name)
    return str(value) if value else default


HF_REPO_ID = get_setting("HF_MODEL_REPO", DEFAULT_HF_MODEL_REPO) or DEFAULT_HF_MODEL_REPO
HF_TOKEN = get_setting("HF_TOKEN")


def log(message: str) -> None:
    """Write an immediately flushable milestone to the Cloud app logs."""
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[nuclei-app {timestamp}] {message}", flush=True)


def log_exception(label: str, exc: Exception) -> None:
    log(f"{label}: {type(exc).__name__}: {exc}")
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()


log(
    f"startup: HF repo={HF_REPO_ID}, token_configured={bool(HF_TOKEN)}, "
    f"torch={torch.__version__}"
)


@st.cache_resource(show_spinner=False)
def download_model_file(filename: str, repo_id: str, token: str | None) -> Path:
    """Download one file from HF and return its local cached path."""
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            token=token,
        )
    )


@st.cache_data(show_spinner=False)
def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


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


st.title("Automated cell nuclei counting")
st.caption(
    "Fine-tuned Mask R-CNN instance segmentation on H&E patches. "
    "Research/educational use only — not a clinical tool."
)

try:
    log(f"startup: begin {CONFIG_FILENAME} download")
    with st.spinner("Loading model configuration from Hugging Face..."):
        config_path = download_model_file(CONFIG_FILENAME, HF_REPO_ID, HF_TOKEN)
        config = load_config(str(config_path))
    log(f"startup: {CONFIG_FILENAME} loaded path={config_path} bytes={config_path.stat().st_size}")
except Exception as exc:
    log_exception(f"startup: {CONFIG_FILENAME} load failed", exc)
    st.error(
        f"Could not load `{CONFIG_FILENAME}` from Hugging Face repo "
        f"`{HF_REPO_ID}`: {type(exc).__name__}: {exc}"
    )
    st.stop()

data_cfg, model_cfg = config.get("data", {}), config.get("model", {})

with st.sidebar:
    st.header("Model")
    st.caption(f"Hugging Face repo: `{HF_REPO_ID}`")
    st.caption(
        f"Files: `{CONFIG_FILENAME}`, `{WEIGHTS_FILENAME}`. "
        "Weights download on first inference."
    )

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

    device_options = ["auto", "cpu"]
    if torch.cuda.is_available():
        device_options.append("cuda")
    device_choice = st.selectbox("Device", options=device_options, index=0)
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

st.subheader("Input image")
uploaded = st.file_uploader(
    "Upload an H&E image patch",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
)
if uploaded is not None:
    st.image(
        uploaded,
        caption=uploaded.name,
        width="stretch",
        alt="Uploaded histology image patch",
    )

run = st.button(
    "Run inference",
    type="primary",
    disabled=uploaded is None,
    icon=":material/play_arrow:",
)

if run and uploaded is not None:
    temp_path: Path | None = None
    try:
        log(f"inference: start uploaded_file={uploaded.name}")
        image_rgb, temp_path = save_upload(uploaded)
        log(f"inference: image decoded shape={image_rgb.shape}")

        log(f"inference: begin {WEIGHTS_FILENAME} download")
        with st.spinner("Downloading model weights from Hugging Face..."):
            checkpoint_path = download_model_file(WEIGHTS_FILENAME, HF_REPO_ID, HF_TOKEN)
        log(f"inference: weights ready path={checkpoint_path} bytes={checkpoint_path.stat().st_size}")

        log(f"inference: begin model load device={device_choice}")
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
        log(f"inference: model loaded device={predictor.device}")

        log("inference: begin predict_masks")
        with st.spinner("Segmenting nuclei..."):
            masks = predictor.predict_masks(str(temp_path))
        log(f"inference: predict_masks complete count={len(masks)}")

        tissue_mask = estimate_tissue_mask(
            image_rgb, int(saturation_threshold), int(value_threshold)
        )
        measurements = calculate_measurements(masks, image_rgb, tissue_mask)
        labels = masks_to_labels(masks, image_rgb.shape[:2])
        overlay = overlay_instances(image_rgb, labels)
        log("inference: measurements and overlay complete")

        st.subheader("Results")
        left, right = st.columns(2)
        with left:
            st.image(
                image_rgb,
                caption="Original",
                width="stretch",
                alt="Original uploaded histology image",
            )
        with right:
            st.image(
                overlay,
                caption="Predicted instances",
                width="stretch",
                alt="Predicted nuclei outlined over the uploaded image",
            )
        if show_tissue:
            st.image(
                tissue_mask,
                caption="Estimated tissue area",
                width="stretch",
                alt="Estimated tissue mask used for area calculations",
            )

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
                st.dataframe(
                    details,
                    hide_index=True,
                    alt="Area and bounding box for each predicted nucleus",
                )
                st.download_button(
                    "Download per-instance CSV",
                    details.to_csv(index=False).encode("utf-8"),
                    file_name="nuclei_instances.csv",
                    mime="text/csv",
                    width="stretch",
                )

        with st.expander("How these numbers are defined"):
            st.markdown(
                "- **Count** = number of non-empty predicted instance masks.\n"
                "- **Union area** = pixels covered by at least one nucleus (overlaps are not double counted).\n"
                "- **Area %** = union area / estimated tissue pixels.\n"
                "- **Density** = nuclei per million tissue pixels; physical cells/mm² would require "
                "calibrated pixel spacing, which is not assumed here."
            )
        log("inference: results rendered")
    except Exception as exc:
        log_exception("inference: failed", exc)
        st.error(f"Inference failed: {type(exc).__name__}: {exc}")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        log("inference: cleanup complete")

st.caption(
    "Model outputs are image-analysis aids. Tissue masks are heuristic and pale tissue or "
    "artifacts can be misclassified. No clinical claim is made."
)
