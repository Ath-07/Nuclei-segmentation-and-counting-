# Automated Cell Nuclei Counting and Density Estimation

> **Report template — results pending.** No archive was downloaded into the authoring workspace, no training or test evaluation has run, and no independent annotations have been created. Do not present placeholder content as an experimental result. Fill all bracketed fields only after validating the corresponding artifacts.

## 1. Problem definition and motivation

Given a histopathology image patch, segment individual nuclei and report (1) the number of valid instances, (2) union area in pixels, (3) nuclei area percentage of estimated tissue pixels, and (4) nuclei per million tissue pixels. This is instance segmentation and quantitative measurement, not image classification. Outputs are image-analysis aids, not a diagnosis.

## 2. Dataset source, license, and inspection

- Source: NuInsSeg, [Zenodo record 10518968](https://zenodo.org/records/10518968); Kaggle mirror: [ipateam/nuinsseg](https://www.kaggle.com/datasets/ipateam/nuinsseg).
- Zenodo metadata identifies CC BY 4.0 and a ZIP file of 1,627,427,342 bytes. Cite the dataset paper/record and comply with attribution/license terms.
- Dataset-page description: 665 H&E image patches, >30,000 manually segmented nuclei, 31 human/mouse organs. **This is external metadata, not this run's measured dataset statistics.**
- Kaggle runtime directory inspection observed per-organ `tissue images`, `label masks`, `label masks modify`, `mask binary` variants, `nuclei border/disk*`, distance/weighted maps, overlays, and `vague areas/mask binary`. Pair source images only from `tissue images` with the same relative path under `label masks`; use `vague areas/mask binary` for ignore regions, not as nuclei labels. Record measured mask encoding/dimensions and validate overlays after running the updated discovery. Other derived folders are excluded intentionally.
- Measured summary: image count **[pending]**; dimensions **[pending]**; instance-count distribution **[pending]**; mask encoding **[pending]**; organ/specimen metadata **[pending]**; exclusions/errors and resolution **[pending]**.
- Specimen/patient grouping: **[available/not available; explain field source]**. If unavailable, the 70/15/15 split is reproducible image-level and may leak correlated patches; if available, verify all groups are disjoint.

## 3. Data curation and annotation review

Describe how images were matched to instance masks, inspect a random set of overlaid pairs, and summarize malformed annotations without silently dropping records. State how ambiguous regions (if present in the downloaded annotation format) were represented or excluded; the parser must not assume these semantics.

The NuInsSeg source page describes ambiguous-area masks. This project discovers them separately, validates spatial alignment, clips positive training masks in those pixels, and excludes those pixels from final instance metrics. The torchvision RPN may still treat those locations as negative background examples; this is a known limitation unless custom ignore-region handling is added.

### Independent manual annotations (assignment requirement)

No independent annotation work is prefilled or claimed. Complete this workflow and record provenance:

1. Generate `results/manifest.csv` and `results/splits.json`; select 10--15 varied **training/validation** images (organ/stain/density range). Keep test examples untouched.
2. Open images in CVAT or QuPath. Annotate each clearly identifiable nucleus as an individual polygon/brush region; keep touching nuclei separate when a visible boundary supports it. Exclude tissue background, stain precipitate, folds, debris, and ambiguous regions; record ambiguous objects in notes rather than inventing boundaries. Include every unambiguous in-frame nucleus, including partial edge nuclei under a consistent rule.
3. Export CVAT instance masks as COCO polygons or masks; export QuPath detections/annotations as GeoJSON. Save exports separately in `annotations/independent/<tool>/`; never overwrite published masks. Keep a CSV with image ID, annotator, date, tool/version, annotation protocol, and review status.
4. Import with `coco_image_instances` or `qupath_geojson_instances` in `src/annotation_utils.py`; inspect source dimensions and overlay every imported mask. Compare using one-to-one IoU matching and report count, area, precision/recall, and disagreements.
5. Resolve disagreements by a second review or retain them as documented ambiguity; report agreement and protocol changes. **Only update this section after humans perform and verify the work.**

Completed image IDs: **[pending]**  
Annotator/tool/version: **[pending]**  
Inter-annotator or independent-vs-published agreement: **[pending]**  
Disagreement themes/resolution: **[pending]**

## 4. Preprocessing, split, and augmentation

Report seed, manifest hash/version, image resolution, train/validation/test counts, and group-disjointness check. The default split target is 70/15/15 (seed 19); rounding/group constraints can change exact percentages. Images use bilinear resizing and instance IDs nearest-neighbor. Training-only augmentations are horizontal/vertical flips, quarter turns, and mild brightness/contrast changes. Validation and test are unaugmented.

Tissue area is estimated from HSV: pixels are tissue if saturation exceeds the configured threshold or value is below the near-white threshold, followed by morphological closing. Save/inspect tissue masks. Limitations include pale tissue under-segmentation, artifacts/background inclusion, and no substitute for pathologist review.

## 5. Models and training

### Classical baseline

Approximate hematoxylin optical-density projection, Otsu threshold (dark stain foreground), morphological opening/closing, distance transform, peak-derived markers, and OpenCV watershed. Record tuned parameters **using training/validation only**: [pending]. Touching regions, stain variability, folds, and artifacts can cause merges/splits.

### Zero-shot foundation baseline

Optional original Segment Anything ViT-B, no fine-tuning and no ground-truth prompts. Automatic mask generation uses fixed `points_per_side`, predicted-IoU/stability filters, area limits, and duplicate mask-IoU suppression; results are cached. Record checkpoint provenance/hash and parameters: [pending]. SAM's generic object masks need not correspond one-to-one with nuclei; the pipeline is a baseline, not a nuclei-specific foundation model. Mark unavailable instead of substituting fabricated outcomes.

### Fine-tuned Mask R-CNN

Torchvision Mask R-CNN ResNet-50 FPN pretrained weights, adapted to background/nucleus classes. Each source instance supplies a binary mask, box, class label, and area. Empty targets have correctly shaped tensors. Record pretrained weight identifier, runtime/library versions, GPU, input size, batch size, optimizer, learning-rate schedule, AMP status, number of epochs, and training time: **[pending]**.

Defaults: image side 1024, batch 2, SGD (LR 0.005, momentum 0.9), weight decay 0.0005, ReduceLROnPlateau, mixed precision, early stopping after 7 non-improving epochs. The best checkpoint is selected by validation count MAE. Latest checkpoint includes optimizer/scheduler/scaler state for resume. Record any changes and checkpoint hash: **[pending]**.

## 6. Measurements and evaluation protocol

For predicted masks `M_i`, count non-empty instances. Total nuclei area is the pixel count of `union(M_i)`, never the sum of overlapping masks. Area percentage is `100 * nuclei_union_pixels / tissue_pixels`; density is `count / tissue_pixels * 1,000,000`. Do not report mm²/cells/mm² without calibrated pixel spacing.

Match predicted and ground-truth instances with Hungarian one-to-one assignment, accept pairs at mask IoU >= 0.5, and count unmatched prediction/GT as FP/FN. Instance IoU and Dice average accepted pairs; AJI+ adds unmatched instance area to the denominator; PQ is `sum(matched IoU)/(TP+0.5*FP+0.5*FN)`. Count metrics are per-image MAE, RMSE, bias; nuclei-area percentage MAE is reported in percentage points. All methods use the exact same saved test IDs; tune none on test.

## 7. Numerical comparison

**Pending until final test evaluation is actually run.** Populate only from `results/evaluation/comparison.csv`.

| Method | Test images | Instance IoU | Instance Dice | AJI+ | PQ | Detection precision | Detection recall | Count MAE | Count RMSE | Count bias | Area-% MAE (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Otsu + watershed | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| SAM ViT-B zero-shot | pending/not run | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| Fine-tuned Mask R-CNN | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

Explain missing methods/results and never treat `not_run` as a score.

## 8. Visual examples and failure analysis

Insert panels saved under `results/evaluation/failure_analysis/`. Select best and worst held-out examples mechanically from measured errors, not by inventing cases. Discuss undercount/overcount, touching/overlapping instances, low contrast, dense tissue, staining variation, and artifacts only where the actual examples support those descriptions.

`failure_category_impact.csv` summarizes measurable error for automated tags. Tags such as low contrast, staining variation, artifact, dense tissue, and touching-boundary are image/annotation heuristics, not pathologist-verified diagnoses; report their rule and validate visually. Results and example IDs: **[pending]**.

Current tag rules are: low contrast when the grayscale 95th-to-5th percentile range is below 45; staining variation when the standard deviation of four quadrant mean HSV saturation values exceeds 25; possible artifact when >2% of pixels are both HSV value >248 and saturation >100; dense-tissue heuristic at >=75 GT nuclei per million tissue pixels; touching-boundary heuristic when neighboring pixels have different positive GT labels. These thresholds are descriptive flags, not tuned biological definitions.

## 9. Limitations and responsible use

Annotation style/ambiguity, dataset composition, patch-level sampling, domain/stain shifts, slide background estimation, instance overlap representation, model confidence calibration, and the pixel-only scale limit generalization. SAM's generic masks can fragment/merge nuclei. Classical stain thresholds are brittle. Independent manual annotations are a required follow-up if not yet performed. This system is research/educational software and is not clinically validated or intended to make clinical decisions.

## 10. Run on a new image

On Kaggle/Colab GPU, install `requirements.txt`, place the actual trained `weights/best_maskrcnn.pth` in the project folder and use the same `image_size` and thresholds as training. In the notebook's last setup/function cell, run:

```python
result = predict("/path/to/new_histology_patch.png")
print({key: value for key, value in result.items() if key != "visualization"})
plt.imshow(result["visualization"])
plt.axis("off")
```

The function loads the saved model on first invocation (no retraining), estimates tissue area, and returns pixel measurements plus an RGB instance overlay. A missing checkpoint or invalid/empty tissue mask raises an explicit error. No physical scale is inferred.

## 11. Reproducibility checklist

- [ ] Record Python/PyTorch/torchvision/OpenCV/NumPy/scikit-learn versions, accelerator, seeds and config.
- [ ] Inspect archive structure and verify representative image/mask overlays.
- [ ] Save and checksum manifest and split; verify split IDs disjoint and complete (and groups disjoint where applicable).
- [ ] Complete and document independent annotations for 10--15 images separately from published labels.
- [ ] Train/resume only in Kaggle/Colab GPU; retain epoch history and checkpoint.
- [ ] Freeze all thresholds before final test; evaluate exactly the same held-out images for each available method.
- [ ] Save per-image CSV, aggregate table, panels, and failure impact before filling results above.
