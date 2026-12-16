# Multi-Class Tomato Leaf Disease Classification

Code for the seminar paper *"A Dataset-Driven Deep Learning Framework for Multi-Class Tomato Leaf Disease Classification"* (Scientific Writing, MSc Computer Science, University of Basel, 2026).

An ImageNet-pretrained EfficientNet-B0 is fine-tuned to classify tomato leaf images into 11 classes (10 diseases and healthy). Three training configurations are compared, and robustness is tested by pasting leaves onto unseen cluttered backgrounds.

## Files

| File | Purpose |
|---|---|
| `prep.py` | Loads the images, resizes them to 176×176 and creates leaf masks for background replacement |
| `train.py` | Trains the three configurations: `baseline`, `full`, `full_nobg` |
| `evaluate.py` | Computes test metrics, runs the background-shift test and creates the figures |
| `requirements.txt` | Required Python libraries |

## Dataset

The dataset is not included in this repository. Download the **Tomato Leaves Dataset** (11 classes) from Kaggle:
https://www.kaggle.com/datasets/ashishmotwani/tomato

and place it like this:

```
data/
  train/<class name>/*.jpg
  valid/<class name>/*.jpg
```

The paper uses a stratified 25% sample of every class.

## Usage

```bash
pip install -r requirements.txt

mkdir weights
curl -L -o weights/effb0.pth https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b0-355c32eb.pth

python prep.py
python train.py baseline full full_nobg
python evaluate.py
```

## Results

| Configuration | Test accuracy | Macro-F1 | Accuracy on unseen backgrounds |
|---|---|---|---|
| Baseline | 94.6% | 95.0% | 61.9% |
| Full pipeline | 95.1% | 95.6% | 82.6% |
| Full pipeline without background replacement | 96.4% | 96.6% | 64.6% |

Background replacement reduces the accuracy loss on unseen backgrounds from about 34 to 15.5 percentage points.

## Acknowledgement

The code was written with the assistance of Claude (Anthropic).
