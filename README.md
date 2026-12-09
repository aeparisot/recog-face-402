# recog-face-402

Face recognition on Celebrity Faces: a pretrained **ResNet-18** backbone produces a 512-d face embedding, trained with an **ArcFace** head. Images are YuNet face crops by default (`config.crop_faces`). The training script is still named `alexnet.py`.

## TODO

All in `alexnet.py` unless noted:

- [ ] Fix `freeze_features=True` for ResNet: it still freezes `self.backbone.features`, which only AlexNet has, so it now crashes. Freeze every backbone layer except `fc` instead
- [ ] Update `tests/test_alexnet.py` for ResNet: `AlexNetEmbedderTests` still builds `AlexNetEmbedder` and checks `classifier[6]` (4096 in) and `features`; it should build `ResNetEmbedder` / `build_embedder` and check `fc` (512 in)
- [ ] Update the module docstring: it still says "AlexNet + ArcFace", runs `drafts/draft-alexnet.py`, and lists a `--no-crop` flag that `parse_args` does not have (cropping is only set with `config.crop_faces`)
- [ ] Rename `alexnet.py` (and its test file) now that it trains ResNet-18
- [ ] Fix `drop_last=False` crashing BatchNorm when the last training batch has 1 image (e.g. `--per-celebrity 9`)
- [ ] Try an ArcFace margin of ~0.2–0.3 if training does not converge
- [ ] Try SGD or a learning-rate scheduler instead of plain Adam
- [ ] Optionally evaluate as verification: compare test embeddings with each celebrity's mean training embedding, or score same/different pairs with a cosine threshold
- [ ] Draw the confusion matrix for the report
- [x] Switch the backbone from AlexNet to ResNet-18 (`ResNetEmbedder`, built through `build_embedder`)
- [x] Train on YuNet face crops (`config.crop_faces`)
- [x] Train a single model on all folds and evaluate on a held-out test set (`--test-folds`)
- [x] Save model weights (`.pth`, see [Saving and loading models](#saving-and-loading-models))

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

## Training

Run from the project folder so `data/` is found:

```bash
python alexnet.py              # full LOOCV: 10 folds, 10 epochs each
python alexnet.py --quick      # quick check: 2 images per celebrity, 1 epoch, 2 folds
```

`--epochs`, `--rounds` (folds to leave out) and `--per-celebrity` (images per celebrity per fold) override the defaults. Only a run with all 10 rounds is a full LOOCV result.

Training uses the YuNet face crops. To use the full photos instead, set `crop_faces=False` in `config`.

### One train/test split

To train a single model instead of running LOOCV, hold out one or more folds (numbered 1–10) as the test set:

```bash
python alexnet.py --test-folds 10                         # train on folds 1-9, test on fold 10
python alexnet.py --test-folds 9 10 --train-folds 1 2 3   # choose the training folds too
```

The training and test folds must not overlap. The trained model is always saved to `runs/<timestamp>/split/model.pth`.

## Saving and loading models

Only a `--test-folds` run saves a model, to `runs/<timestamp>/split/model.pth`. LOOCV trains 10 throwaway models just to measure accuracy, so none of them are saved.

The weights are stored in half precision (float16), which halves the file size; a ResNet-18 model is about 23 MB (AlexNet models were about 115 MB). `load_model` converts them back to float32. `runs/` is gitignored.

The file holds the ResNet-18 and ArcFace weights, the `config` used for training, and the celebrity → class index mapping. Models saved before the switch hold AlexNet weights and no longer load. To use a saved model:

```python
from alexnet import load_model, predict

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
python tests/test_alexnet.py -v
python tests/test_unpack_data.py -v
```

The embedder tests in `tests/test_alexnet.py` still expect AlexNet and will fail until they are updated (see TODO).
