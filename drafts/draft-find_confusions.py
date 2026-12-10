"""
Test a saved ResNet-18 + ArcFace model (no training) and pull out the images of the celebrity
pairs it mixes up most often (default: the top 3 pairs).

A pair counts mistakes in both directions: A predicted as B plus B predicted as A.

The model only gives honest mistakes on images it never trained on, so --test-folds must be folds
that were held out when the model was trained (a model saved by `resnet18.py --test-folds 10`
was trained on folds 1-9: test it on fold 10). The checkpoint does not record its training folds.

Usage (run from the project folder so data/ is found):
    python drafts/draft-find_confusions.py --model runs/<timestamp>/split/model.pth --test-folds 10
    python drafts/draft-find_confusions.py --model ... --test-folds 10 --top 5
    python drafts/draft-find_confusions.py --model ... --test-folds 10 --pair "Kate Winslet" "Scarlett Johansson"

Writes to runs/<timestamp>-confusions/:
    predictions.csv          every test image: fold, path, true celebrity, predicted celebrity, correct
    confusion_matrix.png/csv for the tested folds, same format as resnet18.py
    top_mixups.txt           every confused pair, most mistakes first, with the count in each direction
    mixups/<n>_<A>__<B>/     copies of that pair's mixed-up images, named true__pred__fold__file.jpg
    mixups/<n>_<A>__<B>.png  contact sheet of those images with their labels
"""
import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project folder
import matplotlib.pyplot as plt  # resnet18 already selects the Agg backend
import torch
from PIL import Image
from torch.utils.data import DataLoader

import resnet18 as rn
from unpack_data import run_extraction


def parse_args():
    num_folds = rn.config().num_folds
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--model", required=True, help="model.pth saved by resnet18.py --test-folds")
    parser.add_argument("--test-folds", type=int, nargs="+", required=True,
                        help=f"folds to test on (1-{num_folds}); must be folds the model did not train on")
    parser.add_argument("--top", type=int, default=3, help="how many of the most-confused pairs to extract (default 3)")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"),
                        help="extract this one pair instead of the top pairs (both directions)")
    args = parser.parse_args()
    for k in args.test_folds:
        if not 1 <= k <= num_folds:
            parser.error(f"fold numbers must be 1-{num_folds}, got {k}")
    return args


def load_checkpoint(path):
    """ like rn.load_model, but also accepts checkpoints from the older backbone-comparison script,
    whose config has an extra 'backbone' entry (only ResNet-18 weights fit this model) """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = dict(checkpoint["config"])
    backbone = saved.pop("backbone", "resnet18")
    if backbone != "resnet18":
        sys.exit(f"{path} holds {backbone} weights; this script only loads ResNet-18 models")
    known = rn.config.__dataclass_fields__
    config = rn.config(**{k: v for k, v in saved.items() if k in known})
    config.device = rn.pick_device()
    class_to_idx = checkpoint["class_to_idx"]

    model = rn.build_embedder(config)
    head = rn.ArcFaceHead(config, len(class_to_idx))
    model.load_state_dict(rn.full_precision(checkpoint["model_state"]))
    head.load_state_dict(rn.full_precision(checkpoint["head_state"]))
    model.to(config.device).eval()
    head.to(config.device).eval()
    return model, head, config, class_to_idx


def test_model(args):
    """ predict every image in the test folds; returns (records, out_dir) where
    records are (fold, path, true, predicted) """
    model, head, config, class_to_idx = load_checkpoint(args.model)
    folds = run_extraction(cropped=config.crop_faces)  # same fixed folds the model was trained with
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    test = sorted(set(args.test_folds))
    rows = np.concatenate([folds[k - 1] for k in test])
    fold_of = np.repeat(test, folds.shape[1])
    print(f"testing {args.model} on folds {test} ({len(rows)} images, device {config.device})")

    loader = DataLoader(rn.FaceDataset(rows, class_to_idx, rn.test_transform),
                        batch_size=config.batch_size, shuffle=False)  # no shuffle: predictions follow rows
    labels, preds = rn.predict(model, head, loader, config.device)
    records = [(int(f), str(p), idx_to_class[int(t)], idx_to_class[int(q)])
               for f, p, t, q in zip(fold_of, rows[:, 0], labels, preds)]

    out_dir = os.path.join("runs", time.strftime("%Y%m%d-%H%M%S") + "-confusions")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "path", "true", "predicted", "correct"])
        for fold, path, true, pred in records:
            writer.writerow([fold, path, true, pred, int(true == pred)])
    rn.save_confusion_matrix(labels, preds, class_to_idx, out_dir, title=f"Test folds {test}")
    return records, out_dir


def ranked_pairs(records):
    """ every confused pair as (count, (A, B), {direction: count}), most mistakes first;
    ties are broken alphabetically so the order is always the same """
    directions = Counter((true, pred) for _, _, true, pred in records if true != pred)
    totals = Counter()
    for (true, pred), n in directions.items():
        totals[tuple(sorted((true, pred)))] += n
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [(n, (a, b), {f"{a} -> {b}": directions[(a, b)], f"{b} -> {a}": directions[(b, a)]})
            for (a, b), n in ranked]


def contact_sheet(rows, path):
    """ grid of the mixed-up images, each titled with the true and predicted celebrity and the fold """
    cols = min(4, len(rows))
    nrows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3 * cols, 3.4 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (fold, img_path, true, pred) in zip(axes.flat, rows):
        ax.imshow(Image.open(img_path).convert("RGB"))
        ax.set_title(f"true: {true}\npredicted: {pred}\nfold {fold}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")  # keep the 3-line titles inside the image
    plt.close(fig)


def extract_pair(records, a, b, out_dir, rank):
    """ copy one pair's mixed-up images to out_dir/<rank>_<A>__<B>/ and draw their contact sheet """
    mixups = [r for r in records if r[2] != r[3] and {r[2], r[3]} == {a, b}]
    folder = os.path.join(out_dir, f"{rank}_{a}__{b}".replace(" ", "_"))
    if not mixups:
        print("    no images: this pair was never mixed up")
        return folder
    os.makedirs(folder, exist_ok=True)
    for fold, path, true, pred in mixups:
        name = f"{true}__{pred}__fold{fold}__{os.path.basename(path)}".replace(" ", "_")
        shutil.copy(path, os.path.join(folder, name))
        print(f"    fold {fold}: {true} -> {pred}: {path}")
    contact_sheet(mixups, folder + ".png")
    return folder


def main():
    args = parse_args()
    records, out_dir = test_model(args)

    pairs = ranked_pairs(records)
    with open(os.path.join(out_dir, "top_mixups.txt"), "w") as f:
        for n, (a, b), split in pairs:
            f.write(f"{n}\t{a} <-> {b}\t" + ", ".join(f"{d}: {c}" for d, c in split.items()) + "\n")
    correct = sum(t == p for _, _, t, p in records)
    print(f"accuracy {correct / len(records):.4f} ({correct}/{len(records)}), "
          f"{len(records) - correct} mistakes in {len(pairs)} confused pairs")

    if args.pair:
        names = {r[2] for r in records}
        for name in args.pair:
            if name not in names:
                sys.exit(f"unknown celebrity {name!r}; choose from: {', '.join(sorted(names))}")
        chosen = [p for p in pairs if set(p[1]) == set(args.pair)] or [(0, tuple(args.pair), {})]
    else:
        chosen = pairs[:args.top]
        if len(pairs) > args.top and chosen and pairs[args.top][0] == chosen[-1][0]:
            print(f"note: other pairs tie with #{args.top} ({chosen[-1][0]} each); see top_mixups.txt")

    mixup_dir = os.path.join(out_dir, "mixups")
    for rank, (n, (a, b), split) in enumerate(chosen, start=1):
        detail = " (" + ", ".join(f"{d}: {c}" for d, c in split.items()) + ")" if split else ""
        print(f"{rank}. {a} <-> {b}: {n} mistake{'' if n == 1 else 's'}{detail}")
        extract_pair(records, a, b, mixup_dir, rank)
    print(f"images and contact sheets in {mixup_dir}, full ranking in {os.path.join(out_dir, 'top_mixups.txt')}")


if __name__ == "__main__":
    main()
