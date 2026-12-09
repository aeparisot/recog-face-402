# recog-face-402

Face recognition on Celebrity Faces: a pretrained **ResNet-18** backbone produces a 512-d face embedding, trained with an **ArcFace** head. Images are YuNet face crops by default (`config.crop_faces`). The training script is `resnet18.py`.

## TODO

- [x] Draw the confusion matrix for the report (in `resnet18.py`, see [Confusion matrix](#confusion-matrix))

## Model

`ResNetEmbedder` loads torchvision's `resnet18` with ImageNet weights and replaces its last layer (`fc`, 512 → 1000 ImageNet classes) with 512 → `embedding_dim` (512), followed by BatchNorm. `ArcFaceHead` scores the embedding against one learned weight per celebrity with scale `s = 30` and margin `m = 0.5`.

The training and loading code create the model through `build_embedder(config)`, so a different backbone only needs a change there.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Intel (x86_64) Mac users:** PyTorch's last Intel Mac release (torch 2.2.2) only supports Python 3.8–3.12. If your default `python3` is 3.13 or newer, `pip install` will fail with "no version that satisfies the requirement torch". Create the venv with an older Python instead:

```bash
python3.12 -m venv .venv
```

Apple Silicon Macs, Linux, and Windows can use Python 3.10–3.14.

## Data

Download `Celebrity Faces Dataset.zip` from D2L (Assessments → Final Project) and put it in the project folder, next to `resnet18.py`. If your browser saved it as `Celebrity_Faces_Dataset.zip`, rename it. The first run extracts it to `data/Celebrity Faces Dataset` and crops every image with YuNet into `data/Celebrity Faces Cropped` (about a minute); later runs reuse the crops. `data/Celebrity Faces Cropped/crop_report.csv` lists whether a face was found in each image.

If you already extracted the zip yourself, make sure the 17 celebrity folders are in `data/Celebrity Faces Dataset/`.

The first run also downloads the ImageNet ResNet-18 weights (about 45 MB) to `~/.cache/torch/hub/checkpoints`, so it needs an internet connection.

## Training

Run from the project folder so `data/` is found:

```bash
python resnet18.py              # full LOOCV: 10 folds, 10 epochs each
python resnet18.py --quick      # quick check: 2 images per celebrity, 1 epoch, 2 folds
```

`--epochs`, `--rounds` (folds to leave out) and `--per-celebrity` (images per celebrity per fold) override the defaults. Only a run with all 10 rounds is a full LOOCV result.

Training uses the YuNet face crops. To use the full photos instead, set `crop_faces=False` in `config`.

### One train/test split

To train a single model instead of running LOOCV, hold out one or more folds (numbered 1–10) as the test set:

```bash
python resnet18.py --test-folds 10                         # train on folds 1-9, test on fold 10
python resnet18.py --test-folds 9 10 --train-folds 1 2 3   # choose the training folds too
```

The training and test folds must not overlap. The trained model is always saved to `runs/<timestamp>/split/model.pth`.

## Confusion matrix

Every run saves a confusion matrix for the report:

- LOOCV: `runs/<timestamp>/confusion_matrix.png`, pooled over all left-out folds, so each image is predicted once by a model that never saw it
- `--test-folds`: `runs/<timestamp>/split/confusion_matrix.png`, for the held-out folds

Rows are the true celebrity, columns the prediction. Each cell shows its count, the shading is the row-normalized rate, and the title shows the overall accuracy. The raw counts are saved next to it as `confusion_matrix.csv`. The PNG is drawn with matplotlib.

`confusion_summary.txt` is saved in the same folder. It lists each celebrity's accuracy (worst first) and the 10 pairs that are confused most often, counting mistakes in both directions. To get it for a matrix that was already saved, without training again:

```bash
python resnet18.py --summary results/20261208-212052/confusion_matrix.csv
```

## Results

`results/20261208-212052` is the full LOOCV run (10 folds, 10 epochs each): **95.5%** accuracy (1623/1700). The most confused pair is Kate Winslet and Scarlett Johansson (7 mistakes between them); see `confusion_summary.txt` there.

## Saving and loading models

Only a `--test-folds` run saves a model, to `runs/<timestamp>/split/model.pth`. LOOCV trains 10 throwaway models just to measure accuracy, so none of them are saved.

The weights are stored in half precision (float16), which halves the file size; a ResNet-18 model is about 23 MB (AlexNet models were about 115 MB). `load_model` converts them back to float32. `runs/` is gitignored.

The file holds the ResNet-18 and ArcFace weights, the `config` used for training, and the celebrity → class index mapping. Models saved before the switch hold AlexNet weights and no longer load. To use a saved model:

```python
from resnet18 import load_model, predict

model, head, config, class_to_idx = load_model("runs/<timestamp>/split/model.pth")
labels, preds = predict(model, head, test_loader, config.device)
```

`load_model` returns the model in eval mode on the best available device (CUDA, Apple Silicon MPS, or CPU). Pass `device="cpu"` to choose one yourself.

## TensorBoard

Each run logs train loss and test accuracy per epoch to `runs/<timestamp>/fold_<k>` (or `runs/<timestamp>/split` for a `--test-folds` run):

```bash
tensorboard --logdir runs
```

## Tests

```bash
python tests/test_resnet18.py -v
python tests/test_unpack_data.py -v
```
