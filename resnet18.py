"""
ResNet-18 + ArcFace for facial recognition on Celebrity Faces
Usage (run from the project folder so data/ is found):
    python resnet18.py
    -> full LOOCV (accuracy only, no models saved)
    python resnet18.py --quick
    -> quick check: 2 images per celebrity, 1 epoch, 2 folds
    python resnet18.py --test-folds 10
    -> one split: train on folds 1-9, test on 10, save model.pth (float16)
    python resnet18.py --test-folds 9 10 --train-folds 1 2 3
    -> pick both sides of the split
    python resnet18.py --summary results/<run>/confusion_matrix.csv
    -> no training: per-celebrity accuracy and most confused pairs from a saved matrix
Training uses the YuNet face crops; set crop_faces=False in config for the full photos.
Both modes save confusion_matrix.png (report figure), confusion_matrix.csv (raw counts) and
confusion_summary.txt (per-celebrity accuracy, most confused pairs) to the run folder.
"""
import argparse
import importlib
import time
import math
import os
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # write files only, no window (works on servers without a display)
import matplotlib.pyplot as plt

from unpack_data import run_extraction

np.random.seed(42)
torch.manual_seed(42)

# image processing for ResNet (ImageNet weights)
img_dim = (224, 224)
imgnet_mean = [0.485, 0.456, 0.406]
imgnet_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(img_dim),
    transforms.ToTensor(),  # pil image -> tensor
    transforms.Normalize(imgnet_mean, imgnet_std),])

test_transform = transforms.Compose([
    transforms.Resize(img_dim),
    transforms.ToTensor(),
    transforms.Normalize(imgnet_mean, imgnet_std),])

folds = 10
batch_size = 32
epochs = 10
lr = 1e-4

emb_dim = 512
arcface_scale = 30.0

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"

@dataclass
class config:
    """settings for the run"""
    # tuning needed
    
    seed: int = 42
    num_folds: int = 10
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-4
    freeze_features: bool = False  # True = only train the new fc embedding layer, BatchNorm and ArcFace head
    crop_faces: bool = True #train/test on YuNet face crops
    embedding_dim: int = 512  # size of the face embedding
    arcface_scale: float = 30.0  # s: radius of the hypersphere the cosines are scaled to
    arcface_margin: float = 0.5  # m: angular margin in radians (TODO: try ~0.2-0.3 if training does not converge)

    device: str = field(default_factory=pick_device)


class FaceDataset(Dataset):
    """turn (image, celeb) into (tensor, index)"""

    def __init__(self, rows, class_to_idx, transform):
        self.paths = rows[:, 0]
        self.labels = np.array([class_to_idx[name] for name in rows[:, 1]])
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), int(self.labels[idx])

class ResNetEmbedder(nn.Module):
    """Pretrained ResNet whose last layer outputs a face embedding instead of 1000 ImageNet scores."""

    def __init__(self, config):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        if config.freeze_features:  # freeze the pretrained conv layers; fc (replaced below) stays trainable
            for param in self.backbone.parameters():
                param.requires_grad = False

        # replace the last layer (512 -> 1000 classes) with 512 -> embedding (new layers are trainable)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, config.embedding_dim)
        self.bn = nn.BatchNorm1d(config.embedding_dim)  # common in ArcFace models, stabilizes the embedding

    def forward(self, images):
        return self.bn(self.backbone(images))

def build_embedder(config):
    return ResNetEmbedder(config)

class ArcFaceHead(nn.Module):
    """from the paper, loss is a softmax over s*cos(theta+m) for true and s*cos(theta) for all other classes"""

    def __init__(self, config, num_classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, config.embedding_dim))  # one center per celebrity
        nn.init.xavier_uniform_(self.weight)
        self.scale = config.arcface_scale
        margin = config.arcface_margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        # when theta + m would go past pi, cos(theta + m) stops decreasing; fall back to a linear penalty
        self.threshold = math.cos(math.pi - margin)
        self.fallback = math.sin(math.pi - margin) * margin

    def cosine(self, embeddings):
        """Cosine similarity between each embedding and each celebrity center, shape (batch, num_classes)."""
        return F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)

    def forward(self, embeddings, labels):
        cos = self.cosine(embeddings)
        sin = torch.sqrt(1.0 - cos ** 2)
        cos_plus_m = cos * self.cos_m - sin * self.sin_m  # cos(theta + m)
        cos_plus_m = torch.where(cos > self.threshold, cos_plus_m, cos - self.fallback)

        is_target = F.one_hot(labels, num_classes=cos.size(1)).bool()
        logits = torch.where(is_target, cos_plus_m, cos)  # margin only on the true celebrity
        return logits * self.scale

def train_one_epoch(model, head, loader, loss_fn, 
                    optimizer, device):
    model.train()
    head.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(head(model(images), labels), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)

def predict(model, head, loader, device):
    """ predict celeb with the highest cosine similarity """
    model.eval()
    head.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            pred = head.cosine(model(images.to(device))).argmax(dim=1)
            all_labels.append(labels.numpy())
            all_preds.append(pred.cpu().numpy())

    # TODO: optionally evaluate as verification instead: 
    # compare test embeddings with the mean
    # training embedding of each celebrity, or 
    # score same/different pairs with a cosine threshold

    return np.concatenate(all_labels), np.concatenate(all_preds)

def half_precision(state_dict):
    """ float32 weights -> float16 (halves the file to ~114 MB); integer buffers such as
    BatchNorm's num_batches_tracked are kept as they are """
    return {name: t.detach().cpu().half() if t.is_floating_point() else t.detach().cpu()
            for name, t in state_dict.items()}

def full_precision(state_dict):
    """ undo half_precision: float16 weights -> float32 for training/inference """
    return {name: t.float() if t.is_floating_point() else t for name, t in state_dict.items()}

def save_model(path, model, head, config, class_to_idx):
    """ save everything needed to rebuild the trained model to a .pth file:
    the weights of the embedder and the ArcFace head (in float16), the config and the celeb -> index mapping """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "model_state": half_precision(model.state_dict()),
        "head_state": half_precision(head.state_dict()),
        "config": asdict(config),
        # plain str keys (not numpy str_) so torch.load(weights_only=True) accepts the file
        "class_to_idx": {str(name): int(i) for name, i in class_to_idx.items()},
    }
    torch.save(checkpoint, path)
    print(f"saved model to {path}")

def load_model(path, device=None):
    """ rebuild a model saved with save_model; returns (model, head, config, class_to_idx)
    in eval mode, ready for predict() """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config_ = config(**checkpoint["config"])
    config_.device = device or pick_device()  # the saving machine's device may not exist here
    class_to_idx = checkpoint["class_to_idx"]

    model = build_embedder(config_)
    head = ArcFaceHead(config_, len(class_to_idx))
    model.load_state_dict(full_precision(checkpoint["model_state"]))
    head.load_state_dict(full_precision(checkpoint["head_state"]))
    model.to(config_.device).eval()
    head.to(config_.device).eval()
    return model, head, config_, class_to_idx

def train_test(train_folds, test_folds, folds, class_to_idx, config, log_dir, run_name, save_path=None):
    """ train one fresh model on the folds in train_folds, test it on the folds in test_folds
    (both are lists of 0-based fold indices and must not overlap)
    logs training loss and test accuracy on a tensorboard under log_dir/run_name
    if save_path is given, the trained model is saved there as a .pth file
    returns (labels, preds, model, head) """

    if set(train_folds) & set(test_folds):
        raise ValueError(f"train and test folds overlap: {sorted(set(train_folds) & set(test_folds))}")

    train_rows = np.concatenate([folds[i] for i in train_folds])
    test_rows = np.concatenate([folds[i] for i in test_folds])

    lone_last_batch = len(train_rows) % config.batch_size == 1
    train_loader = DataLoader(FaceDataset(train_rows, class_to_idx, train_transform),
                              batch_size=config.batch_size, shuffle=True, drop_last=lone_last_batch)
    test_loader = DataLoader(FaceDataset(test_rows, class_to_idx, test_transform),
                             batch_size=config.batch_size, shuffle=False)

    # new model and head for every call (every LOOCV fold, or one --test-folds split)
    # in LOOCV this gives us clean estimates of how the model performs on all data when it is unseen;
    # for a single model, hold out some folds as the test set: --test-folds 10 trains on folds 1-9 and tests on 10

    model= build_embedder(config).to(config.device)
    head = ArcFaceHead(config, len(class_to_idx)).to(config.device)
    loss_fn = nn.CrossEntropyLoss() # arcface uses standard ce
    trainable= [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=config.lr)

    # TODO: try with SGD or lr scheduler

    # tb init
    writer = SummaryWriter(log_dir=os.path.join(log_dir, run_name))
    labels, preds, accuracy = 0, 0, 0

    for epoch in range(config.epochs):
        loss = train_one_epoch(model, head, train_loader, loss_fn, opt, config.device)
        labels, preds = predict(model, head, test_loader, config.device)
        accuracy = (labels == preds).mean()
        # tb writing + cli logging
        writer.add_scalar("train/loss", loss, epoch+1)
        writer.add_scalar("test/accuracy", accuracy, epoch+1)
        print(f"{run_name}, epoch {epoch+1}/{config.epochs}: loss={loss:.4f}, accuracy={accuracy:.4f}")
    writer.close() # close the writer (this flushes the logs to disk)
    print(f"{run_name}: trained on folds {[i+1 for i in train_folds]}, "
          f"tested on folds {[i+1 for i in test_folds]}. Test accuracy: {accuracy:.4f}")

    if save_path is not None:
        save_model(save_path, model, head, config, class_to_idx)

    return labels, preds, model, head

def run_fold(k, folds, class_to_idx, config, log_dir):
    """ run one round of LOOCV (train on every fold except k, test on k)
    LOOCV models are only for measuring accuracy and are not saved; use --test-folds to keep a model """

    torch.manual_seed(config.seed + k)
    run_name = f"fold_{k + 1}"
    train_folds = [i for i in range(config.num_folds) if i != k]
    labels, preds, _, _ = train_test(train_folds, [k], folds, class_to_idx, config, log_dir, run_name)
    return labels, preds

def subset_folds(folds, per_celebrity):
    """ helper for quick test """
    num_folds, fold_size, _ = folds.shape
    num_celebs = fold_size // 10
    blocks = folds.reshape(num_folds, num_celebs, 10, 2)[:, :, :per_celebrity, :]
    return blocks.reshape(num_folds, num_celebs * per_celebrity, 2)

def confusion_matrix(labels, preds, num_classes):
    """ rows are true, columns are predicted """
    mat = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(mat, (labels, preds), 1)
    return mat

def plot_confusion_matrix(mat, class_names, path, title="Confusion matrix"):
    """ save the confusion matrix as a png (rows = true celebrity, columns = predicted)
    each cell shows its count; the color is the row-normalized rate, so a dark diagonal means
    every image of that celebrity was recognized. the title shows the overall accuracy """
    mat = np.asarray(mat)
    n = len(class_names)
    if mat.shape != (n, n):
        raise ValueError(f"matrix is {mat.shape} but there are {n} class names")

    rows = mat.sum(axis=1, keepdims=True)
    rates = np.divide(mat, rows, out=np.zeros(mat.shape), where=rows > 0)
    total = mat.sum()
    accuracy = np.trace(mat) / total if total else 0.0

    size = max(6, 0.5 * n + 3)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of the true celebrity's images")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title} (accuracy {accuracy:.1%}, n={total})")
    for i in range(n):
        for j in range(n):
            if mat[i, j]:
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if rates[i, j] > 0.5 else "black")

    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)  # free the figure; LOOCV and repeated runs would otherwise pile them up
    print(f"saved confusion matrix to {path}")
    return path

def save_confusion_matrix(labels, preds, class_to_idx, out_dir, title="Confusion matrix"):
    """ build the confusion matrix from predict() output and save it to out_dir as
    confusion_matrix.png (figure for the report) and confusion_matrix.csv (the raw counts) """
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    mat = confusion_matrix(np.asarray(labels), np.asarray(preds), len(class_names))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "confusion_matrix.csv"), "w") as f:
        f.write("true \\ predicted," + ",".join(class_names) + "\n")
        for name, row in zip(class_names, mat):
            f.write(name + "," + ",".join(str(v) for v in row) + "\n")
    plot_confusion_matrix(mat, class_names, os.path.join(out_dir, "confusion_matrix.png"), title)
    summarize_confusion(mat, class_names, os.path.join(out_dir, "confusion_summary.txt"))
    return mat

def most_confused(mat, class_names, top_k=10):
    """ the top_k celebrity pairs the model mixes up most, counting mistakes in both directions
    returns a list of (total, a, b, a_as_b, b_as_a) """
    mat = np.asarray(mat)
    pairs = []
    for i in range(len(class_names)):
        for j in range(i + 1, len(class_names)):
            total = mat[i, j] + mat[j, i]
            if total:
                pairs.append((int(total), class_names[i], class_names[j], int(mat[i, j]), int(mat[j, i])))
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    return pairs[:top_k]

def summarize_confusion(mat, class_names, path, top_k=10):
    """ write per-celebrity accuracy (worst first) and the most confused pairs to a text file """
    mat = np.asarray(mat)
    rows = mat.sum(axis=1)
    per_class = np.divide(mat.diagonal(), rows, out=np.zeros(len(class_names)), where=rows > 0)
    total = mat.sum()

    lines = [f"overall accuracy: {np.trace(mat) / total if total else 0.0:.2%} ({np.trace(mat)}/{total})", "",
             "per-celebrity accuracy (worst first):"]
    for k in np.argsort(per_class, kind="stable"):
        lines.append(f"  {class_names[k]:<20} {per_class[k]:7.1%}  ({mat[k, k]}/{rows[k]})")

    lines += ["", f"most confused pairs (top {top_k}):"]
    for count, a, b, a_as_b, b_as_a in most_confused(mat, class_names, top_k):
        lines.append(f"  {a} <-> {b}: {count}  ({a} as {b}: {a_as_b}, {b} as {a}: {b_as_a})")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return path

def read_confusion_csv(path):
    """ load a confusion_matrix.csv written by save_confusion_matrix; returns (mat, class_names) """
    with open(path) as f:
        rows = [line.rstrip("\n").split(",") for line in f if line.strip()]
    class_names = rows[0][1:]
    mat = np.array([[int(v) for v in row[1:]] for row in rows[1:]], dtype=int)
    if mat.shape != (len(class_names), len(class_names)):
        raise ValueError(f"{path}: matrix is {mat.shape} but there are {len(class_names)} class names")
    return mat, class_names

def parse_args(defaults):
    """ this gives us the ability to override the training defaults from the command line """
    parser = argparse.ArgumentParser(description="Train ResNet-18 + ArcFace on Celebrity Faces")
    parser.add_argument("--quick", action="store_true", 
                        help="run a quick test, same as --per-celebrity 2 --epochs 1 --rounds 2",)
    parser.add_argument("--per-celebrity", type=int, default=10,
                        help="number of images per celebrity to use for training (default: 10)")
    parser.add_argument("--epochs", type=int, default=defaults.epochs,
                        help=f"number of epochs to train (default: {defaults.epochs})")
    parser.add_argument("--rounds", type=int, default=defaults.num_folds,
                        help=f"how many folds to leave out, 1-{defaults.num_folds} (default LOOCV: {defaults.num_folds})")
    parser.add_argument("--test-folds", type=int, nargs="+",
                        help=f"skip LOOCV and run one split: test on these folds (1-{defaults.num_folds}); "
                             "the model is always saved")
    parser.add_argument("--train-folds", type=int, nargs="+",
                        help="with --test-folds: train on these folds (default: every fold not tested on)")
    parser.add_argument("--summary", metavar="CSV",
                        help="no training: write confusion_summary.txt next to a saved confusion_matrix.csv")

    args = parser.parse_args()
    if args.quick:
        args.per_celebrity = 2
        args.epochs = 1
        args.rounds = 2
    if args.train_folds and not args.test_folds:
        parser.error("--train-folds needs --test-folds")
    for k in (args.test_folds or []) + (args.train_folds or []):
        if not 1 <= k <= defaults.num_folds:
            parser.error(f"fold numbers must be 1-{defaults.num_folds}, got {k}")
    if args.test_folds and set(args.test_folds) & set(args.train_folds or []):
        parser.error("--train-folds and --test-folds overlap")
    return args

def main():
    args = parse_args(config())
    if args.summary:
        mat, class_names = read_confusion_csv(args.summary)
        summarize_confusion(mat, class_names, os.path.join(os.path.dirname(args.summary), "confusion_summary.txt"))
        return
    config_ = config(epochs=args.epochs)
    np.random.seed(config_.seed)

    folds = run_extraction(cropped=config_.crop_faces)
    if args.per_celebrity < 10:
        folds = subset_folds(folds, args.per_celebrity)

    celebrities = np.unique(folds[:, :, 1])
    class_to_idx = {name: i for i, name in enumerate(celebrities)}
    print("config:", config_)
    log_dir = os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))

    # one train/test split instead of LOOCV
    if args.test_folds:
        test_folds = [k - 1 for k in args.test_folds]  # cli is 1-based, folds array is 0-based
        if args.train_folds:
            train_folds = [k - 1 for k in args.train_folds]
        else:
            train_folds = [i for i in range(config_.num_folds) if i not in test_folds]
        torch.manual_seed(config_.seed)
        labels, preds, _, _ = train_test(train_folds, test_folds, folds, class_to_idx, config_, log_dir,
                                         "split", save_path=os.path.join(log_dir, "split", "model.pth"))
        print(f"Test accuracy: {np.mean(labels == preds):.4f}")
        save_confusion_matrix(labels, preds, class_to_idx, os.path.join(log_dir, "split"),
                              title=f"Test folds {sorted(args.test_folds)}")
        return

    # LOOCV
    results = [run_fold(k, folds, class_to_idx, config_, log_dir) for k in range(args.rounds)]
    accuracies = [np.mean(labels == preds) for labels, preds in results]
    all_labels = np.concatenate([labels for labels, _ in results])
    all_preds = np.concatenate([preds for _, preds in results])

    print(f"Average accuracy over {args.rounds} folds: {np.mean(all_labels == all_preds):.4f}")
    print(f"fold std: {np.std(accuracies):.4f}")

    # one matrix over every left-out fold: each image is counted once, predicted by the model that never saw it
    save_confusion_matrix(all_labels, all_preds, class_to_idx, log_dir,
                          title=f"LOOCV, {args.rounds} folds")

if __name__ == "__main__":
    main()