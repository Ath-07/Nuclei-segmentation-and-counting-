# Nuclei Segmentation & Counting

A Streamlit app for analyzing H&E histology image patches. It uses a fine-tuned Mask R-CNN model to identify individual nuclei, then estimates their count and the tissue area they occupy.

**[Open the demo](https://yb2zruqwuu62zq8jazhdhv.streamlit.app/)** · **[Model weights](https://huggingface.co/Athshetwe/nuclei-maskrcnn)**

Upload a PNG, JPEG, TIFF, or BMP image patch to view the predicted nuclei overlay and:

- **Nuclei count:** number of detected instances.
- **Nuclei area:** total covered pixels; overlaps are counted once.
- **Tissue area and nuclei area percentage:** tissue area is estimated from image color.
- **Density:** detected nuclei per million estimated tissue pixels.
- **Per-nucleus details:** area and bounding box, downloadable as a CSV.

## Model and workflow

The detector is a **Mask R-CNN with a ResNet-50 FPN backbone**, initialized with torchvision's pretrained weights and fine-tuned to recognize nuclei. Its mask head predicts each nucleus separately, including nuclei that touch.

The project includes a NuInsSeg data-preparation and training workflow, training-only image augmentation, and evaluation tools for comparing instance masks and counts. It also provides an Otsu/watershed baseline and an optional zero-shot Segment Anything baseline.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The app downloads its public model configuration and weights from Hugging Face when needed. Inference runs on CPU; CUDA can be selected when available.

## Project

- `streamlit_app.py`: image upload and inference interface
- `src/`: segmentation, measurements, and evaluation
- `notebooks/`: training and analysis workflow
- `configs/config.yaml`: model and pipeline settings

This project is for research and education, not clinical use. Density is pixel-based, not cells per physical area; that requires calibrated image scale. Tissue-area estimation is heuristic and may misclassify pale tissue or artifacts.
