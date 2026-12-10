# Tomato Leaf Disease Detection with a CNN

Classify tomato leaf photos as **Healthy** or **Late blight** with a convolutional neural network
trained **from scratch** (TensorFlow/Keras) on a subset of PlantVillage, with a Streamlit UI that
uses the real trained model.

> Scope: the model knows exactly **two classes of tomato leaves**. It cannot diagnose other plants
> or diseases — any image is forced into one of the two classes. Not a substitute for expert diagnosis.

## Folder structure

```
tomato-leaf-disease-cnn/
├── app.py                      Streamlit UI (loads saved model, never trains)
├── requirements.txt
├── pytest.ini
├── .streamlit/config.toml
├── notebooks/
│   ├── 02_plant_leaf_cnn.ipynb    teaching notebook (15 chapters, executed with outputs)
│   └── ANSWERS.md
├── src/
│   ├── config.py          paths, pinned dataset commit, image size, hyper-parameters
│   ├── download_data.py   GitHub API listing + raw downloads, per-file git SHA-1 verification
│   ├── export_demo.py     copies held-out test images (+ untrained classes) to data/demo/ for UI testing
│   ├── data.py            image validation/loading, resize, leaf grouping, group split, tf.data, augmentation
│   ├── model.py           CNN definition (Rescaling → 4×[Conv2D+MaxPool] → GAP → Dense → softmax)
│   ├── evaluate.py        metrics, learning curves, confusion matrix, image grids, feature maps
│   ├── artifacts.py       save/load model + class mapping + metadata
│   ├── predict.py         LeafPredictor used by the app
│   ├── train.py           end-to-end training script
│   └── ui_style.py
├── tests/                 preprocessing, real-model inference, headless UI tests
├── data/
│   ├── raw/plantvillage/{Tomato___healthy,Tomato___Late_blight}/   3 500 images (git-ignored)
│   ├── raw/leaf-map.json  official leaf grouping from the dataset authors
│   ├── manifest.csv       one row per image (+ checksum)
│   └── splits.csv         image → leaf group → train/val/test
├── models/                leaf_cnn.keras, class_mapping.json, metadata.json
└── outputs/               learning curves, confusion matrix, feature maps, misclassified images, metrics.json
```

## Setup
Same as the other projects — Python 3.11 recommended.

* **This Mac:** `conda activate ml-tf` (already contains everything; Jupyter kernel "Python 3.11 (ml-tf)").
* **Fresh environment:**
  ```bash
  cd tomato-leaf-disease-cnn
  python3.11 -m venv .venv && source .venv/bin/activate      # Windows: py -3.11 -m venv .venv ; .venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  python -m ipykernel install --user --name ml-tf --display-name "Python 3.11 (ml-tf)"
  ```

## Get the data (once, ≈61 MB, ≈3–5 min)
```bash
cd tomato-leaf-disease-cnn
python -m src.download_data
```
Downloads the two tomato classes from `spMohanty/PlantVillage-Dataset` at a **pinned commit**, verifies
every image against its git checksum, and fetches the official leaf-grouping map. No git or API key needed.

## Run the notebook
```bash
  cd tomato-leaf-disease-cnn
python -m notebook notebooks/02_plant_leaf_cnn.ipynb
```
Kernel **Python 3.11 (ml-tf)**, run all cells (≈20–30 min on a laptop CPU; training is the slow part).
The notebook downloads the data if missing, explains each step, trains, evaluates and saves the model (Chapter 14).

## Train from the command line
```bash
cd tomato-leaf-disease-cnn
python -m src.train            # full training: up to 12 epochs (≈15–25 min on a dual-core laptop CPU)
python -m src.train --smoke    # 1 epoch on 256 images into outputs/smoke/ (pipeline check only)
```

## Start the UI
```bash
cd tomato-leaf-disease-cnn
python -m streamlit run app.py
```
Left: upload (JPG/JPEG/PNG, ≤10 MB) and preview. Right: predicted class, Healthy/Diseased indicator,
probability and one bar per class. Corrupt, truncated, unsupported (e.g. GIF), tiny or oversized files are
rejected with a clear message. A notice explains that field photos may differ from training images.

### Testing the UI with sample input
**Demo folder of untouched images** — create it once:
```bash
python -m src.export_demo          # -> data/demo/
```
* `data/demo/in_scope/` — 10 healthy + 10 late-blight images from the **held-out test split** (never used for training
  or for choosing the best epoch), one per leaf; the true label is in the file name. In our check the model got 20/20.
* `data/demo/out_of_scope/` — early blight, Septoria leaf spot (tomato) and potato late blight: classes the model
  **never learned**. It still answers "Healthy" or "Late blight", mostly "Late blight" at ~100 % confidence —
  a live demonstration that softmax confidence cannot detect unknown classes.
* `data/demo/labels.csv` lists every file's true label.

Upload any of these with the file uploader and click **Analyze Leaf**. Other options:
* Open **"No photo at hand? Use a held-out test image"** and pick one of the 8 test images (true label shown),
  then click **Analyze Leaf** — these images were never used for training or model selection.
* Or upload any file from `data/raw/plantvillage/Tomato___Late_blight/` or `.../Tomato___healthy/`.
* Try a non-leaf photo to see the limitation: the model still answers one of its two classes.

## How data leakage between photos of the same leaf is prevented
PlantVillage contains several photos of the same physical leaf (different angles / days). Images are grouped by
(1) the dataset's official leaf map, (2) the file-name pattern `<series> Leaf <N>` used for greenhouse photos
(e.g. `GHLB_PS Leaf 17 Day 9`), and (3) a 64-bit difference hash for near-duplicate pictures (≤4 differing bits).
Connected images form one group, and whole groups go to train / validation / test (70/15/15 per class):
**3 500 images → 1 530 groups; no group appears in two splits** (checked in code and in the tests).
This is best-effort: the file-name rule is a heuristic.

## Preprocessing (identical in training and in the app)
`open_image` (validate format, size, decompression-bomb guard, EXIF rotation, convert to RGB) →
bilinear resize to **128×128** (`resize_for_model`) → the model's own first layer `Rescaling(1/255)`.
Augmentation (random flips, ±29° rotation, ±10 % zoom, ±10 % contrast) is applied **only** to training batches.

## Results
Saved model = the one trained by the notebook (seed 42, 12 epochs, 18 min on a dual-core Intel laptop CPU).
Held-out **test set: 530 images** from leaf groups never seen in training or validation.

| Split | Accuracy | Late-blight precision | Late-blight recall | Late-blight F1 | Healthy recall |
|---|---|---|---|---|---|
| Validation (531) | 0.991 | 0.997 | 0.986 | 0.991 | 0.996 |
| **Test (530)** | **0.991** | **0.993** | **0.990** | **0.991** | **0.992** |

Test confusion matrix (rows = actual, columns = predicted): Healthy 238 ✓ / 2 ✗, Late blight 3 ✗ / 287 ✓ —
**5 mistakes in 530**, all shown in notebook Chapter 13. An earlier run of `python -m src.train` with the same settings
reached 0.981 test accuracy, which shows the normal run-to-run spread (parallel data augmentation on CPU is not
bit-for-bit deterministic). Validation loss was still improving at epoch 12, so more epochs might help slightly.

These numbers are high because PlantVillage photos are lab-style and the two classes look very different.
**They do not predict accuracy on field photos.**

## Tests
```bash
cd tomato-leaf-disease-cnn
python -m pytest -q
```
* `tests/test_preprocessing.py` — valid PNG/JPEG, RGBA/greyscale → RGB, corrupt/truncated/GIF/empty/tiny/oversized
  rejection, resize shape/dtype, near-duplicate hashing, leaf-key rules, groups never cross splits,
  augmentation only on the training pipeline.
* `tests/test_inference.py` — real model on real held-out images: valid probabilities, accuracy on 40 test images ≥ 85 %,
  file-path vs uploaded-bytes vs PNG re-encoding consistency, corrupt upload error.
* `tests/test_app.py` — Streamlit `AppTest`: select a held-out image, click **Analyze Leaf**, check the displayed
  class and probability equal the model's output; missing model → training hint.

## Concepts to master before presenting
Pixels, RGB channels, image tensors `(H, W, 3)` and batches `(N, H, W, 3)` · resizing & normalisation ·
why related images must not cross splits · augmentation only for training · convolution, kernels/filters,
feature maps, weight sharing · padding (`same`/`valid`), stride, output-size formula · ReLU · max pooling &
receptive field · parameter counting (`Conv2D(32,(3,3))` on RGB = 896) · global average pooling vs flatten ·
softmax & sparse categorical cross-entropy · backpropagation through conv layers · Adam, ReduceLROnPlateau,
early stopping, dropout · confusion matrix, precision/recall for the disease class · feature-map visualisation ·
error analysis · domain shift and the "closed-world" limitation of softmax classifiers.

## Dataset and licence
PlantVillage (D. P. Hughes & M. Salathé, *An open access repository of images on plant health…*, 2015;
S. P. Mohanty et al., *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science, 2016),
from <https://github.com/spMohanty/PlantVillage-Dataset>, commit `7f7ecc7e…` — licence **CC BY-SA 3.0**
(attribution required; derivatives under the same licence). Only the classes `Tomato___healthy` (1 591 images)
and `Tomato___Late_blight` (1 909 images) are used. Images are lab-style photos with uniform backgrounds;
accuracy on field photos is expected to be lower.
