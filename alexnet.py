"""
AlexNet + ArcFace for facial recognition on Celebrity Faces
Usage:
    python alexnet.py                      
"""
import argparse
import importlib
import time
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from unpack_data import run_extraction

np.random.seed(42)
torch.manual_seed(42)

# image processing for AlexNet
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
    freeze_features: bool = False  # True = only train the classifier layers and the embedding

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

class AlexNetEmbedder(nn.Module):
    """Pretrained AlexNet whose last layer outputs a face embedding instead of 1000 ImageNet scores."""

    def __init__(self, config):
        super().__init__()
        self.backbone = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

        if config.freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        # replace the last layer (4096 -> 1000 classes) with 4096 -> embedding
        self.backbone.classifier[6] = nn.Linear(self.backbone.classifier[6].in_features, config.embedding_dim)
        self.bn = nn.BatchNorm1d(config.embedding_dim)  # common in ArcFace models, stabilizes the embedding

    def forward(self, images):
        return self.bn(self.backbone(images))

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

def run_fold(k, folds, class_to_idx, config, log_dir):
    """ run one round of LOOCV (train on every fold except k)
    logs training loss and test accuracy on a tensorboard """

    torch.manual_seed(config.seed + k)

    test_rows = folds[k]
    train_rows = np.concatenate([folds[i] for i in range(config.num_folds) if i != k])

    train_loader = DataLoader(FaceDataset(train_rows, class_to_idx, train_transform),
                              batch_size=config.batch_size, shuffle=True, drop_last=False)
    # TODO: drop_last=False crashes BatchNorm when the last batch has 1 image (e.g. --per-celebrity 9)
    test_loader = DataLoader(FaceDataset(test_rows, class_to_idx, test_transform),
                             batch_size=config.batch_size, shuffle=False)

    # new model and head for every fold 
    # this gives us clean estimates of how the model performs on all data
    # when it is unseen
    # TODO: figure out how to train a single model on all folds and evaluate on a held-out test set

    model= AlexNetEmbedder(config).to(config.device)
    head = ArcFaceHead(config, len(class_to_idx)).to(config.device)
    loss_fn = nn.CrossEntropyLoss() # arcface uses standard ce
    trainable= [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=config.lr)

    # TODO: try with SGD or lr scheduler

    # tb init
    writer = SummaryWriter(log_dir=os.path.join(log_dir, f"fold_{k +1}"))
    labels, preds, accuracy = 0, 0, 0 

    for epoch in range(config.epochs):
        loss = train_one_epoch(model, head, train_loader, loss_fn, opt, config.device)
        labels, preds = predict(model, head, test_loader, config.device)
        accuracy = (labels == preds).mean()
        # tb writing + cli logging
        writer.add_scalar("train/loss", loss, epoch+1)
        writer.add_scalar("test/accuracy", accuracy, epoch+1)
        print(f"Fold {k+1}, epoch {epoch+1}/{config.epochs}: loss={loss:.4f}, accuracy={accuracy:.4f}")
    writer.close() # close the writer (this flushes the logs to disk)
    print(f"Fold {k+1} left out. Test accuracy: {accuracy:.4f}")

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

def parse_args(defaults):
    """ this gives us the ability to override the training defaults from the command line """
    parser = argparse.ArgumentParser(description="Train AlexNet + ArcFace on Celebrity Faces")
    parser.add_argument("--quick", action="store_true", 
                        help="run a quick test, same as --per-celebrity 2 --epochs 1 --rounds 2",)
    parser.add_argument("--per-celebrity", type=int, default=10,
                        help="number of images per celebrity to use for training (default: 10)")
    parser.add_argument("--epochs", type=int, default=defaults.epochs,
                        help=f"number of epochs to train (default: {defaults.epochs})")
    parser.add_argument("--rounds", type=int, default=defaults.num_folds,
                        help=f"how many folds to leave out, 1-{defaults.num_folds} (default LOOCV: {defaults.num_folds})")

    args = parser.parse_args()
    if args.quick:
        args.per_celebrity = 2
        args.epochs = 1
        args.rounds = 2
    return args

def main():
    args = parse_args(config())
    config_ = config(epochs=args.epochs)
    np.random.seed(config_.seed)

    folds = run_extraction()
    if args.per_celebrity < 10:
        folds = subset_folds(folds, args.per_celebrity)

    celebrities = np.unique(folds[:, :, 1])
    class_to_idx = {name: i for i, name in enumerate(celebrities)}
    print("config:", config_)

    # LOOCV 
    log_dir = os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    results = [run_fold(k, folds, class_to_idx, config_, log_dir) for k in range(args.rounds)]
    accuracies = [np.mean(labels == preds) for labels, preds in results]
    all_labels = np.concatenate([labels for labels, _ in results])
    all_preds = np.concatenate([preds for _, preds in results])

    print(f"Average accuracy over {args.rounds} folds: {np.mean(all_labels == all_preds):.4f}")
    print(f"fold std: {np.std(accuracies):.4f}")

    # TODO: draw confusion matrix for the report
    # TODO: save model weights 

if __name__ == "__main__":
    main()