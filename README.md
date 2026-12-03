# recog-face-402

## TODO

All in `alexnet.py`:

- [ ] Fix `drop_last=False` crashing BatchNorm when the last training batch has 1 image (e.g. `--per-celebrity 9`)
- [ ] Try an ArcFace margin of ~0.2–0.3 if training does not converge
- [ ] Try SGD or a learning-rate scheduler instead of plain Adam
- [ ] Optionally evaluate as verification: compare test embeddings with each celebrity's mean training embedding, or score same/different pairs with a cosine threshold
- [ ] Train a single model on all folds and evaluate on a held-out test set
- [ ] Draw the confusion matrix for the report
- [ ] Save model weights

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

## TensorBoard

Each run logs train loss and test accuracy per epoch to `runs/<timestamp>/fold_<k>`:

```bash
tensorboard --logdir runs
```

## Tests

```bash
python tests/test_alexnet.py -v
python tests/test_unpack_data.py -v
```
