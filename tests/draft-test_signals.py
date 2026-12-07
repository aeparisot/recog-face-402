"""Tests for the training signals in alexnet.py: the train loss and test accuracy that run_fold
logs to TensorBoard, and the values main() feeds into it.

Run from the project folder:
    .venv/bin/python tests/draft-test_signals.py -v

Most tests swap AlexNet for a tiny stand-in model (same interface, also ends in BatchNorm1d) and use
small synthetic images in a temp folder, so they take seconds. RealAlexNetSignalTests uses the real
pretrained AlexNet on a handful of synthetic images.
"""
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torchvision import transforms

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import alexnet  # noqa: E402

LOSS_TAG = "train/loss"
ACC_TAG = "test/accuracy"
SMALL = (16, 16)
SMALL_TRANSFORM = transforms.Compose([transforms.Resize(SMALL), transforms.ToTensor()])
COLORS = [(220, 30, 30), (30, 220, 30), (30, 30, 220), (220, 220, 30)]


class TinyEmbedder(nn.Module):
    """Stand-in for AlexNetEmbedder: flatten -> linear -> BatchNorm1d, same config interface."""

    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(3 * SMALL[0] * SMALL[1], config.embedding_dim)
        self.bn = nn.BatchNorm1d(config.embedding_dim)

    def forward(self, images):
        return self.bn(self.fc(images.flatten(1)))


def make_folds(root, num_folds, num_classes, per_class, size=SMALL, noise_seed=0):
    """Write solid-color images (one color per class, plus a little noise) and return a
    (num_folds, num_classes * per_class, 2) array of (path, class name), like run_extraction()."""
    rng = np.random.default_rng(noise_seed)
    folds = []
    for k in range(num_folds):
        rows = []
        for c in range(num_classes):
            for i in range(per_class):
                pixels = np.clip(np.array(COLORS[c]) + rng.integers(-20, 21, (*size, 3)), 0, 255)
                path = os.path.join(root, f"f{k}_c{c}_{i}.png")
                Image.fromarray(pixels.astype(np.uint8)).save(path)
                rows.append((path, f"celeb_{c}"))
        folds.append(rows)
    return np.array(folds)


def read_scalars(run_dir):
    """{tag: [(step, value), ...]} for every scalar TensorBoard logged in run_dir."""
    events = EventAccumulator(run_dir)
    events.Reload()
    return {tag: [(e.step, e.value) for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}


def small_config(**overrides):
    settings = dict(num_folds=3, epochs=3, batch_size=4, lr=1e-2, embedding_dim=16, device="cpu")
    settings.update(overrides)
    return alexnet.config(**settings)


class SignalTestCase(unittest.TestCase):
    """Runs alexnet.run_fold with the tiny model and small transforms, in a temp folder."""

    use_tiny_model = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log_dir = os.path.join(self.tmp.name, "runs")
        if not self.use_tiny_model:
            return
        for name, value in [("AlexNetEmbedder", TinyEmbedder),
                            ("train_transform", SMALL_TRANSFORM),
                            ("test_transform", SMALL_TRANSFORM)]:
            patcher = mock.patch.object(alexnet, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def run_fold(self, k, folds, config):
        class_to_idx = {name: i for i, name in enumerate(np.unique(folds[:, :, 1]))}
        labels, preds = alexnet.run_fold(k, folds, class_to_idx, config, self.log_dir)
        return labels, preds, read_scalars(os.path.join(self.log_dir, f"fold_{k + 1}"))


class LoggedSignalTests(SignalTestCase):
    """What gets written to TensorBoard: where, under which tags, how many points, valid values."""

    def setUp(self):
        super().setUp()
        self.config = small_config()
        self.folds = make_folds(self.tmp.name, num_folds=3, num_classes=3, per_class=2)
        self.labels, self.preds, self.scalars = self.run_fold(0, self.folds, self.config)

    def test_writes_to_fold_subfolder(self):
        self.assertEqual(os.listdir(self.log_dir), ["fold_1"])
        self.assertTrue(any(f.startswith("events.out.tfevents")
                            for f in os.listdir(os.path.join(self.log_dir, "fold_1"))))

    def test_exactly_loss_and_accuracy_tags(self):
        self.assertEqual(set(self.scalars), {LOSS_TAG, ACC_TAG})

    def test_one_point_per_epoch_steps_start_at_1(self):
        expected_steps = list(range(1, self.config.epochs + 1))
        for tag in (LOSS_TAG, ACC_TAG):
            with self.subTest(tag):
                self.assertEqual([step for step, _ in self.scalars[tag]], expected_steps)

    def test_loss_is_finite_and_positive(self):
        for _, value in self.scalars[LOSS_TAG]:
            self.assertTrue(math.isfinite(value))
            self.assertGreater(value, 0)

    def test_accuracy_is_a_fraction_of_the_test_fold(self):
        n_test = len(self.folds[0])
        for _, value in self.scalars[ACC_TAG]:
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)
            # accuracy = correct / n_test, so value * n_test is a whole number
            self.assertAlmostEqual(value * n_test, round(value * n_test), places=4)

    def test_last_logged_accuracy_matches_returned_predictions(self):
        self.assertEqual(len(self.labels), len(self.folds[0]))
        self.assertAlmostEqual(self.scalars[ACC_TAG][-1][1], np.mean(self.labels == self.preds), places=6)

    def test_returned_labels_are_the_left_out_fold(self):
        class_to_idx = {name: i for i, name in enumerate(np.unique(self.folds[:, :, 1]))}
        expected = np.array([class_to_idx[name] for name in self.folds[0][:, 1]])
        np.testing.assert_array_equal(self.labels, expected)


class SignalValueTests(SignalTestCase):
    """The logged numbers are the ones the training loop computed, and they move the right way."""

    def test_logged_loss_is_train_one_epoch_return_value(self):
        folds = make_folds(self.tmp.name, num_folds=3, num_classes=2, per_class=2)
        fake_losses = iter([3.0, 2.0, 1.0])
        with mock.patch.object(alexnet, "train_one_epoch", lambda *a, **kw: next(fake_losses)):
            _, _, scalars = self.run_fold(0, folds, small_config())
        self.assertEqual([v for _, v in scalars[LOSS_TAG]], [3.0, 2.0, 1.0])

    def test_logged_accuracy_is_computed_from_predict(self):
        folds = make_folds(self.tmp.name, num_folds=3, num_classes=2, per_class=2)
        labels = np.array([0, 0, 1, 1])
        outputs = iter([np.array([1, 1, 0, 0]), np.array([0, 1, 0, 0]), np.array([0, 0, 1, 1])])
        with mock.patch.object(alexnet, "predict", lambda *a, **kw: (labels, next(outputs))):
            _, _, scalars = self.run_fold(0, folds, small_config())
        self.assertEqual([v for _, v in scalars[ACC_TAG]], [0.0, 0.25, 1.0])

    def test_train_loss_is_mean_per_image(self):
        # with lr=0 nothing changes, so the epoch loss must equal the mean cross-entropy over all
        # images (weighted by batch size, including a short last batch)
        torch.manual_seed(0)
        config = small_config(lr=0.0, batch_size=4)
        folds = make_folds(self.tmp.name, num_folds=1, num_classes=3, per_class=3)
        rows = folds[0][:7]  # 7 images -> batches of 4 and 3
        class_to_idx = {name: i for i, name in enumerate(np.unique(rows[:, 1]))}
        loader = torch.utils.data.DataLoader(alexnet.FaceDataset(rows, class_to_idx, SMALL_TRANSFORM),
                                             batch_size=4, shuffle=False)
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, config.embedding_dim))  # no BN: same in train/eval
        head = alexnet.ArcFaceHead(config, len(class_to_idx))
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.SGD(list(model.parameters()) + list(head.parameters()), lr=0.0)
        epoch_loss = alexnet.train_one_epoch(model, head, loader, loss_fn, opt, "cpu")

        images = torch.stack([loader.dataset[i][0] for i in range(len(rows))])
        labels = torch.tensor(loader.dataset.labels)
        expected = loss_fn(head(model(images), labels), labels).item()
        self.assertAlmostEqual(epoch_loss, expected, places=4)

    def test_loss_falls_and_accuracy_rises_on_learnable_data(self):
        # each class is a distinct color, so the model should learn it within a few epochs
        folds = make_folds(self.tmp.name, num_folds=3, num_classes=3, per_class=4)
        _, _, scalars = self.run_fold(0, folds, small_config(epochs=15, lr=1e-2))
        losses = [v for _, v in scalars[LOSS_TAG]]
        accuracies = [v for _, v in scalars[ACC_TAG]]
        self.assertLess(losses[-1], losses[0] * 0.5, f"loss did not fall: {losses}")
        self.assertGreaterEqual(accuracies[-1], 0.9, f"accuracy did not rise: {accuracies}")

    def test_each_fold_logs_separately(self):
        folds = make_folds(self.tmp.name, num_folds=3, num_classes=2, per_class=2)
        config = small_config(epochs=2)
        for k in range(3):
            self.run_fold(k, folds, config)
        self.assertEqual(sorted(os.listdir(self.log_dir)), ["fold_1", "fold_2", "fold_3"])
        for k in range(3):
            scalars = read_scalars(os.path.join(self.log_dir, f"fold_{k + 1}"))
            self.assertEqual(len(scalars[LOSS_TAG]), 2, f"fold_{k + 1} has extra or missing points")

    def test_training_set_with_one_leftover_image_still_trains(self):
        # drop_last=False + BatchNorm1d: a last batch of 1 image raises in train mode.
        # 9 training folds x 17 celebrities x 9 images (--per-celebrity 9) = 1377 = 43*32 + 1
        one_row = make_folds(self.tmp.name, num_folds=1, num_classes=2, per_class=1)[0]  # 2 rows
        fold = np.concatenate([np.repeat(one_row[:1], 152, axis=0), one_row[1:]])  # 153 rows, 2 classes
        folds = np.stack([fold] * 10)  # 10 folds -> 9 * 153 = 1377 training rows
        config = small_config(num_folds=10, epochs=1, batch_size=32)
        self.assertEqual((9 * folds.shape[1]) % config.batch_size, 1)
        self.run_fold(0, folds, config)  # should not raise


class MainWiringTests(unittest.TestCase):
    """main() passes the right config and log folder to run_fold."""

    def test_main_passes_a_config_instance_with_cli_epochs(self):
        folds = np.array([[("a.png", "x"), ("b.png", "y")]] * 10)
        seen = []

        def fake_run_fold(k, folds_, class_to_idx, config, log_dir):
            seen.append((config, log_dir))
            labels = np.arange(len(folds_[k])) % len(class_to_idx)
            return labels, labels

        argv = ["alexnet.py", "--epochs", "3", "--rounds", "2"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(alexnet, "run_extraction", return_value=folds), \
                mock.patch.object(alexnet, "run_fold", fake_run_fold), \
                mock.patch("builtins.print"):
            alexnet.main()

        self.assertEqual(len(seen), 2)
        config, log_dir = seen[0]
        self.assertIsInstance(config, alexnet.config, "run_fold got the config class, not an instance")
        self.assertEqual(config.epochs, 3, "--epochs was not passed through to run_fold")
        self.assertTrue(hasattr(config, "device"))
        self.assertEqual(seen[0][1], seen[1][1], "all folds of one run should share a log folder")
        self.assertEqual(os.path.dirname(log_dir), "runs")


class RealAlexNetSignalTests(SignalTestCase):
    """Same signal checks, but with the real pretrained AlexNet and the real 224x224 transforms."""

    use_tiny_model = False

    def test_real_model_logs_valid_signals(self):
        folds = make_folds(self.tmp.name, num_folds=2, num_classes=2, per_class=3, size=(64, 64))
        config = small_config(num_folds=2, epochs=2, batch_size=3, lr=1e-4, embedding_dim=512)
        labels, preds, scalars = self.run_fold(1, folds, config)
        self.assertEqual(set(scalars), {LOSS_TAG, ACC_TAG})
        self.assertEqual([s for s, _ in scalars[LOSS_TAG]], [1, 2])
        self.assertTrue(all(math.isfinite(v) and v > 0 for _, v in scalars[LOSS_TAG]))
        self.assertAlmostEqual(scalars[ACC_TAG][-1][1], np.mean(labels == preds), places=6)


if __name__ == "__main__":
    unittest.main()
