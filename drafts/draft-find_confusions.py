"""
Rerun the ResNet-18 LOOCV and keep the prediction for every image, then pull out the images
of the celebrity pairs that are mixed up most often (default: the top 3 pairs).

A pair counts mistakes in both directions: A predicted as B plus B predicted as A.

The finished LOOCV run (results/20261208-212052) only saved the confusion-matrix counts, not which
images were wrong, so the folds have to be trained again. Same folds, settings and seeds as
`python resnet18.py`; on a different machine or device the predictions can still differ slightly.

Usage (run from the project folder so data/ is found):
    python drafts/draft-find_confusions.py                   # full LOOCV, 10 folds x 10 epochs
    python drafts/draft-find_confusions.py --quick           # check the script: 2 images/celebrity, 1 epoch, 2 folds
    python drafts/draft-find_confusions.py --top 5           # the 5 most-confused pairs instead of 3
    python drafts/draft-find_confusions.py --pair "Natalie Portman" "Scarlett Johansson"   # one chosen pair
    python drafts/draft-find_confusions.py --predictions runs/<timestamp>/predictions.csv
        -> no training: redo the extraction from a finished run's predictions

Writes to runs/<timestamp>/ (or next to --predictions):
    predictions.csv          every test image: fold, path, true celebrity, predicted celebrity, correct
    confusion_matrix.png/csv pooled over the folds, same as resnet18.py
    top_mixups.txt           every confused pair, most errors first, with the count in each direction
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
from PIL import Image

import resnet18 as rn
from unpack_data import run_extraction


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--top", type=int, default=3, help="how many of the most-confused pairs to extract (default 3)")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"),
                        help="extract this one pair instead of the top pairs (both directions)")
    parser.add_argument("--predictions", help="predictions.csv from an earlier run: skip training")
    parser.add_argument("--quick", action="store_true", help="2 images per celebrity, 1 epoch, 2 folds")
    parser.add_argument("--epochs", type=int, default=rn.config().epochs)
    parser.add_argument("--rounds", type=int, default=rn.config().num_folds, help="folds to leave out")
    args = parser.parse_args()
    if args.quick:
        args.epochs, args.rounds = 1, 2
    return args


def contact_sheet(rows, path):
    """grid of the mixed-up images, each titled 'true -> predicted (fold k)'"""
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


def train_and_predict(args):
    """ run the LOOCV folds; returns (records, log_dir) where records are (fold, path, true, predicted) """
    config = rn.config(epochs=args.epochs)
    np.random.seed(config.seed)

    folds = run_extraction(cropped=config.crop_faces)
    if args.quick:
        folds = rn.subset_folds(folds, 2)
    celebrities = np.unique(folds[:, :, 1])
    class_to_idx = {name: i for i, name in enumerate(celebrities)}
    log_dir = os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    print("config:", config)

    records, all_labels, all_preds = [], [], []
    for k in range(args.rounds):
        start = time.time()
        labels, preds = rn.run_fold(k, folds, class_to_idx, config, log_dir)  # same seed (seed + k) as resnet18.py
        paths = folds[k][:, 0]  # the test loader does not shuffle, so predictions follow the fold order
        records += [(k + 1, str(p), str(celebrities[t]), str(celebrities[q])) for p, t, q in zip(paths, labels, preds)]
        all_labels.append(labels)
        all_preds.append(preds)
        print(f"fold {k + 1} took {time.time() - start:.0f} s")

    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "predictions.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "path", "true", "predicted", "correct"])
        for fold, path, true, pred in records:
            writer.writerow([fold, path, true, pred, int(true == pred)])
    rn.save_confusion_matrix(np.concatenate(all_labels), np.concatenate(all_preds), class_to_idx, log_dir,
                             title=f"LOOCV, {args.rounds} folds")
    return records, log_dir


def load_predictions(path):
    with open(path, newline="") as f:
        return [(int(r["fold"]), r["path"], r["true"], r["predicted"]) for r in csv.DictReader(f)]


def ranked_pairs(records):
    """ every confused pair as (count, (A, B), {direction: count}), most errors first;
    ties are broken alphabetically so the order is always the same """
    directions = Counter((true, pred) for _, _, true, pred in records if true != pred)
    totals = Counter()
    for (true, pred), n in directions.items():
        totals[tuple(sorted((true, pred)))] += n
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [(n, (a, b), {f"{a} -> {b}": directions[(a, b)], f"{b} -> {a}": directions[(b, a)]})
            for (a, b), n in ranked]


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
    if args.predictions:
        records, log_dir = load_predictions(args.predictions), os.path.dirname(args.predictions)
    else:
        records, log_dir = train_and_predict(args)

    pairs = ranked_pairs(records)
    with open(os.path.join(log_dir, "top_mixups.txt"), "w") as f:
        for n, (a, b), split in pairs:
            f.write(f"{n}\t{a} <-> {b}\t" + ", ".join(f"{d}: {c}" for d, c in split.items()) + "\n")
    print(f"accuracy {np.mean([t == p for _, _, t, p in records]):.4f}, "
          f"{sum(n for n, _, _ in pairs)} mistakes in {len(pairs)} confused pairs")

    if args.pair:
        names = {r[2] for r in records}
        for name in args.pair:
            if name not in names:
                sys.exit(f"unknown celebrity {name!r}; choose from: {', '.join(sorted(names))}")
        chosen = [p for p in pairs if set(p[1]) == set(args.pair)] or [(0, tuple(args.pair), {})]
    else:
        chosen = pairs[:args.top]
        if len(pairs) > args.top and pairs[args.top][0] == chosen[-1][0]:
            print(f"note: other pairs also have {chosen[-1][0]} mistakes; see top_mixups.txt")

    out_dir = os.path.join(log_dir, "mixups")
    for rank, (n, (a, b), split) in enumerate(chosen, start=1):
        detail = " (" + ", ".join(f"{d}: {c}" for d, c in split.items()) + ")" if split else ""
        print(f"{rank}. {a} <-> {b}: {n} mistakes{detail}")
        extract_pair(records, a, b, out_dir, rank)
    print(f"images and contact sheets in {out_dir}, full ranking in {os.path.join(log_dir, 'top_mixups.txt')}")


if __name__ == "__main__":
    main()
