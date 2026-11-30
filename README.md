# Automated Cell Nuclei Counting and Density Estimation

Instance segmentation and pixel-based measurement for H&E histopathology using NuInsSeg, a classical Otsu/watershed baseline, optional zero-shot SAM ViT-B, and fine-tuned torchvision Mask R-CNN.

> **Status:** Project code and tests are scaffolded; no NuInsSeg archive was present in the workspace, no GPU is available in this Python environment, no model has been trained, and no experimental results or independent manual annotations have been created. `weights/best_maskrcnn.pth` is intentionally absent. Results remain pending until run on Kaggle GPU or Colab GPU.

## Dataset facts and limits

- Dataset record: [NuInsSeg, Zenodo 10518968](https://zenodo.org/records/10518968); public record reports CC BY 4.0 and one `NuInsSeg.zip` file (1,627,427,342 bytes).
- The dataset page describes 665 H&E image patches and more than 30,000 manually segmented nuclei spanning 31 human and mouse organs. These are source-page descriptions, **not counts re-measured from the archive by this project**.
- The archive was not downloaded into the authoring workspace. Its layout has since been observed in the Kaggle runtime: each organ folder has `tissue images`, `label masks`, several derived map/border/binary folders, and `vague areas/mask binary`. NuInsSeg-specific discovery pairs only `tissue images` with the same-relative-path file in `label masks`; corresponding vague-area masks are read as ignore regions. Derived `distance maps`, `nuclei border/disk*`, `label masks modify`, binary/weighted maps, and overlays are not treated as source images or instance GT. Image/label/vague-mask dimensions and missing/extra labels are validated.
- NuInsSeg's source description mentions per-image ambiguous-area masks. Discovery recognizes `ambiguous`/`uncertain`/`ignore` paths, pairs and validates them separately from nucleus instance masks, and records their path/area. The training dataset clips positive target masks in those regions and test/annotation metrics ignore them. Torchvision's stock RPN still treats ambiguous image regions as background negatives; this limitation is documented and would require a custom detector loss to remove fully.
- `src/dataset.py` accepts common image formats and discovers annotation candidates from path/name tokens. It reads indexed/integer/RGB masks; binary masks are split by connected components with a warning because touching instances cannot be recovered from binary semantics alone. If actual archive conventions differ, inspect the files and extend the explicit parser rather than guessing.

## Project layout

```text
notebooks/Cell_Nuclei_Quantification.ipynb
src/
  dataset.py              discovery, mask decoding, splits, PyTorch Dataset
  preprocessing.py        resizing and tissue/background mask
  classical_baseline.py   H-channel Otsu, morphology, distance peaks, watershed
  sam_baseline.py         optional SAM ViT-B, fixed filtering, prediction cache
  model.py                torchvision Mask R-CNN and postprocessing
  train.py                GPU-only fine-tuning, AMP, early stop, checkpoint/resume
  inference.py            saved-checkpoint inference and pixel measurements
  measurements.py         nuclei count, union area, area percentage, density
  evaluation.py           Hungarian one-to-one instance metrics
  visualization.py        instance overlays and error panels
  annotation_utils.py     COCO polygons/RLE and QuPath GeoJSON review
  runtime.py              managed Kaggle/Colab GPU guards
configs/config.yaml
scripts/prepare_dataset.py
scripts/evaluate_all.py
tests/test_core.py
report/Final_Report.md
requirements.txt
weights/                  generated only by actual GPU training; not committed
results/                  manifests, metrics, panels and caches; generated at runtime
```

## GPU runtime setup

Use **Kaggle Notebook with GPU enabled** or **Google Colab with a GPU runtime**. The trainer checks both CUDA and managed-runtime markers and refuses local training. The local workspace was not a supported training runtime. Recommended starting point: 16 GB or less GPU memory, image side 768--1024, batch size 2, mixed precision on. Lower `data.image_size` or batch size in `configs/config.yaml` if memory is insufficient. Work is bounded to 2-D image patches.

### Kaggle

1. Create a Kaggle notebook, enable a GPU accelerator, and attach `ipateam/nuinsseg` as an input dataset (accept its terms if prompted).
2. Set `dataset_root` to the actual attached/extracted directory, commonly beneath `/kaggle/input/`; **inspect it first**. Do not rely on the example path being correct.
3. Clone/upload this project into the notebook working directory. Kaggle input mounts are read-only; outputs/checkpoints belong under `/kaggle/working`.
4. Execute notebook sections in order. Save generated artifacts from `/kaggle/working` as a Kaggle notebook output or dataset if needed.

### Google Colab

1. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
2. Upload the project folder or clone it into `/content`. Either upload the archive to the runtime or explicitly mount Drive in a notebook cell (`from google.colab import drive; drive.mount('/content/drive')`) and set the extracted dataset path yourself. Drive is not mounted automatically.
3. The Zenodo ZIP is about 1.63 GB; allow enough storage and time. Extract it, then use the discovery cell/script to inspect the actual paths and matching masks.
4. Keep checkpoints and outputs in a writable location; copy them to Drive explicitly if persistence is required.

Install the project's lightweight dependencies in the notebook/runtime:

```bash
python -m pip install -r requirements.txt
```

Do not install a local CUDA build or run training on the local machine. PyTorch/torchvision GPU builds should match the managed runtime. SAM is optional; install the official `segment-anything` package and obtain the official ViT-B checkpoint only if running that baseline.

## Run order

1. Inspect and pair the extracted archive:
   ```bash
   python scripts/prepare_dataset.py --dataset-root "/path/to/extracted/NuInsSeg" --output-dir results
   ```
   Inspect `results/manifest.csv`, `results/dataset_summary.json`, and image/mask visual correspondence before training.
2. Review and correct path/threshold settings in `configs/config.yaml`. `group_id` is inferred only from explicit filename patterns such as `patient-*`, `specimen-*`, `slide-*`, `case-*`, or `block-*`; if metadata is absent, a reproducible image-level split is used and leakage risk must be acknowledged. If specimen fields exist in the actual dataset, map them to `group_id` before splitting.
3. Open and run `notebooks/Cell_Nuclei_Quantification.ipynb`. `RUN_TRAINING` is false by default: final/submission use loads an existing saved checkpoint. Set it true only for the GPU training phase.
4. Training can also be started in a GPU notebook after preparation:
   ```bash
   python -m src.train --config configs/config.yaml --manifest results/manifest.csv --splits results/splits.json
   ```
   Resume with `--resume`; the trainer restores optimizer/scheduler/scaler and random-generator state from `weights/best_maskrcnn_latest.pth`.
5. Once training is complete, run evaluation **once** against the fixed held-out test split:
   ```bash
   python scripts/evaluate_all.py --manifest results/manifest.csv --splits results/splits.json --checkpoint weights/best_maskrcnn.pth --output-dir results/evaluation
   ```
   SAM metrics are unavailable unless enabled and its checkpoint/package exist; missing SAM is marked `not_run`, never replaced by fabricated scores.
6. Review `results/evaluation/comparison.csv`, `per_image_metrics.csv`, error panels, and `failure_category_impact.csv`; complete `report/Final_Report.md` from measured outputs.

To review a real independent export, use `scripts/review_annotations.py --image ... --published-mask ... --annotation ... --format coco|qupath [--ambiguous-mask ...]`. SAM's optional original implementation can be installed with `pip install git+https://github.com/facebookresearch/segment-anything.git`; official ViT-B checkpoint URL: `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`. Keep it out of the mandatory requirements so the project runs without it.

## Dataset and annotation safeguards

- `results/splits.json` is deterministic (seed 19 by default), covers every image once, and is verified for overlap. Image-level splitting is used only when usable specimen grouping is unavailable; this can leak patches from the same patient/slide across splits.
- Dataset manifest collection includes relative ID, image dimensions, decoded object count, raw unique annotation value count, available specimen grouping, directory metadata, and recognized organ names when path components identify them. Malformed files stop preparation with explicit errors.
- Training images and masks are resized together: bilinear images, nearest-neighbor instance labels. Training-only augmentation includes flips, quarter-turn rotations, and mild brightness/contrast changes; validation/test have no augmentation.
- The test split is not used for tuning. Classical parameters and Mask R-CNN thresholds must be selected using training/validation data before final test evaluation.
- Tissue area is estimated consistently by excluding near-white, low-saturation pixels in HSV and applying morphological closing. Pale tissue may be omitted and artifacts may be included: inspect saved tissue masks. An empty tissue mask raises an error rather than silently using full image area.
- Density is **nuclei per million tissue pixels**, not cells/mm². Physical units require calibrated pixel spacing, which is not assumed.

## Independent manual annotation (required assignment work)

The project does not claim that anyone has independently annotated data. Follow the workflow in `report/Final_Report.md` for **10--15 representative training/validation images**, keep exports in `annotations/independent/` separate from published labels, document annotator/date/tool, and resolve or report disagreements. Do not select or inspect held-out test images for annotation-based tuning. Use `src/annotation_utils.py` to import CVAT COCO polygons/uncompressed RLE or QuPath GeoJSON and compare independent labels with published labels.

## Metric definitions

- Hungarian one-to-one matching on instance-mask IoU; detections with IoU >= 0.5 are true positives. Unmatched predictions/GT are false positives/negatives.
- Instance IoU/Dice are means across accepted matches (zero when no matches).
- AJI+ uses matched intersections over matched unions plus unmatched instance areas. PQ uses matched IoU sum divided by `TP + 0.5*FP + 0.5*FN` at IoU 0.5.
- Count MAE/RMSE/bias are per-image; area-percentage MAE is in percentage points.
- Pixel area of predicted nuclei is the union, avoiding overlap double counting.

## Checkpoint and resume

Training saves the current best checkpoint to `weights/best_maskrcnn.pth` based on **validation count MAE** and the latest resumable training state to `weights/best_maskrcnn_latest.pth`. Resume with `--resume`, which loads that latest state. Never rename an inference-only best checkpoint and expect optimizer state. Checkpoints are generated only after real training.

## Streamlit inference app

`streamlit_app.py` is a Streamlit Community Cloud–ready inference UI. It downloads `config.yaml` and `best_maskrcnn.pth` from the public Hugging Face model repo `Athshetwe/nuclei-maskrcnn`, so model weights are not stored in this Git repository. It accepts an uploaded image patch and returns the instance overlay plus count, union area, tissue area, area percentage, and density.

Deploy this repository to Streamlit Community Cloud with `streamlit_app.py` as the entry point. Root `requirements.txt` installs the app dependencies. No Hugging Face secrets are required for the public repo. `HF_MODEL_REPO` can be set in secrets/environment to use another repo. Adding `HF_TOKEN` to Streamlit secrets is optional; it avoids unauthenticated-download warnings and gives higher rate limits, and is required only if the model repo is private. Requirements pin CPU-only PyTorch wheels because Community Cloud is CPU-only.

Run locally:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Inference uses the local `src/` code, so no GPU/Kaggle runtime is required; a CPU-only PyTorch/torchvision build works but is slower. Image size, score/NMS thresholds, minimum area, maximum detections, device, and tissue thresholds can be changed in the sidebar.

## Tests

```bash
python -m pytest -q
```

Tests cover instance mask conversion, overlapping-mask union measurements, empty predictions, and one-to-one matching. Run on the supported managed runtime after installing `requirements.txt`.
