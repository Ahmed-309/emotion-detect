# Facial Emotion Detection (Transfer Learning)

A work-in-progress attempt to classify facial expressions into 7 emotions (Anger, Disgust, Fear, Happy, Neutral, Sadness, Surprise) by fine-tuning ImageNet-pretrained DenseNet models in TensorFlow/Keras.

## Dataset
`data/` holds 48×48 grayscale face images in the FER-2013 layout, one folder per emotion:

| Split | Images |
|---|---|
| `data/train` | 28,709 (the notebooks hold out 20% for validation) |
| `data/test` | 7,178 |

The classes are imbalanced: `happy` has 7,215 training images and `disgust` has only 436. `data2/` has the same folder layout and image counts as `data/`.

## Notebooks

### `emotion_detection_transfer learning.ipynb`
- DenseNet169 backbone (frozen) at 48×48 input, with a 256→1024→512 dense head, L2 regularization and dropout
- SGD (lr 0.1) with early stopping, then fine-tuning the full network at lr 0.001
- Shows sample images and a class-distribution bar chart
- Saves the model as `emotion_dete.h5` and `emotion_detection_model.pkl` (both gitignored)

### `emotion_detection_transfer_learning_updated.ipynb`
- DenseNet121 backbone at 96×96 input, with stronger augmentation (rotation, shear, zoom)
- Smaller head (256 units + dropout 0.4), Adam (lr 1e-4), plus `ReduceLROnPlateau` and `ModelCheckpoint`

## Current status
The model does not learn useful features yet:

- **First notebook:** validation accuracy stays at 25.1% for every epoch, and test accuracy is **22.3%**. That is no better than always predicting the most common class.
- **Updated notebook:** validation accuracy slowly climbs to **27.6%** after 30 epochs. Fine-tuning was stopped after its first epoch, and it has not been evaluated on the test set.
- The updated notebook will not run top-to-bottom as it stands. Cell 16 calls `define_compile_model()` without arguments, and `DataFrame.append` no longer exists in pandas 2.x.

## Installation
```bash
git clone https://github.com/Ahmed-309/emotion-detect.git
cd emotion-detect
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install tensorflow pandas numpy matplotlib seaborn plotly scikit-learn jupyter
```
The repo is about 55 MB because the images are included.

## Usage
Both notebooks point to `D:\AI\project\data`. Change the `cd` cell and the `train_dir` / `test_dir` paths to the repo's `data/` folder, then run:
```bash
jupyter notebook
```
Training ran on CPU at about 2–7 minutes per epoch, so a GPU is strongly recommended.

## Project Structure
| Path | Purpose |
|---|---|
| `emotion_detection_transfer learning.ipynb` | First attempt: DenseNet169, 48×48 |
| `emotion_detection_transfer_learning_updated.ipynb` | Second attempt: DenseNet121, 96×96 |
| `data/train`, `data/test` | Face images, one folder per emotion |
| `data2/` | Same layout and counts as `data/` |

## Requirements
- Python 3.10
- TensorFlow 2.17 (Keras 3), pandas, numpy, matplotlib, seaborn, plotly, scikit-learn
