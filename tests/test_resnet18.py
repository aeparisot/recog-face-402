"""Tests for resnet18.py and the image transforms defined in it.

Run from the project folder:
    .venv/bin/python tests/test_resnet18.py -v

Uses only unittest (no pytest needed). The ResNet-18 tests use the pretrained weights cached in
~/.cache/torch/hub/checkpoints; tests that read the real dataset are skipped if data/ is missing.
"""
import glob
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import resnet18  # noqa: E402

DATA_DIR = os.path.join(PROJECT_DIR, "data", "Celebrity Faces Dataset")
MEAN = torch.tensor(resnet18.imgnet_mean).view(3, 1, 1)
STD = torch.tensor(resnet18.imgnet_std).view(3, 1, 1)


def solid_image(color, size=(300, 200), mode="RGB"):
    return Image.new(mode, size, color)


def unnormalize(tensor):
    return tensor * STD + MEAN


class TransformPipelineTests(unittest.TestCase):
    """Resize -> ToTensor -> Normalize, in that order, with the ImageNet weights' expected settings."""

    def test_step_order(self):
        for name, t in [("train", resnet18.train_transform), ("test", resnet18.test_transform)]:
            with self.subTest(name):
                kinds = [type(step) for step in t.transforms]
                # Normalize must come after ToTensor (it needs a tensor in [0, 1])
                self.assertEqual(kinds, [transforms.Resize, transforms.ToTensor, transforms.Normalize])

    def test_normalize_matches_pretrained_weights(self):
        # the mean/std must be the ones the ImageNet weights were trained with
        expected = models.ResNet18_Weights.IMAGENET1K_V1.transforms()
        for t in (resnet18.train_transform, resnet18.test_transform):
            norm = t.transforms[2]
            np.testing.assert_allclose(norm.mean, expected.mean)
            np.testing.assert_allclose(norm.std, expected.std)

    def test_output_shape_and_dtype(self):
        # wide, tall, small and large inputs all come out as 3 x 224 x 224 float
        for size in [(474, 474), (474, 592), (160, 160), (1000, 300), (50, 80)]:
            for t in (resnet18.train_transform, resnet18.test_transform):
                with self.subTest(size=size):
                    out = t(solid_image((10, 20, 30), size))
                    self.assertEqual(tuple(out.shape), (3, 224, 224))
                    self.assertEqual(out.dtype, torch.float32)

    def test_normalized_values_are_exact(self):
        # (pixel / 255 - mean) / std per channel
        color = (255, 128, 0)
        out = resnet18.test_transform(solid_image(color))
        expected = (torch.tensor(color, dtype=torch.float32) / 255 - MEAN.view(3)) / STD.view(3)
        for c in range(3):
            self.assertTrue(torch.allclose(out[c], expected[c].expand(224, 224), atol=1e-5))

    def test_normalization_is_reversible(self):
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)  # already 224, so resize is a no-op
        out = resnet18.test_transform(Image.fromarray(pixels))
        recovered = (unnormalize(out).permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
        np.testing.assert_array_equal(recovered, pixels)

    def test_channel_order_is_rgb_and_chw(self):
        # a pure red image should only light up channel 0 after un-normalizing
        out = unnormalize(resnet18.test_transform(solid_image((255, 0, 0))))
        self.assertTrue(torch.allclose(out[0], torch.ones(224, 224), atol=1e-5))
        self.assertTrue(torch.allclose(out[1:], torch.zeros(2, 224, 224), atol=1e-5))

    def test_value_range(self):
        # black and white images bound every possible normalized value
        lo = resnet18.test_transform(solid_image((0, 0, 0)))
        hi = resnet18.test_transform(solid_image((255, 255, 255)))
        self.assertTrue(torch.allclose(lo[:, 0, 0], -MEAN.view(3) / STD.view(3), atol=1e-5))
        self.assertTrue(torch.allclose(hi[:, 0, 0], (1 - MEAN.view(3)) / STD.view(3), atol=1e-5))
        self.assertGreater(lo.min().item(), -2.2)
        self.assertLess(hi.max().item(), 2.7)

    def test_test_transform_is_deterministic(self):
        rng = np.random.default_rng(1)
        img = Image.fromarray(rng.integers(0, 256, size=(300, 250, 3), dtype=np.uint8))
        self.assertTrue(torch.equal(resnet18.test_transform(img), resnet18.test_transform(img)))

    def test_resize_stretches_instead_of_cropping(self):
        # Resize((224, 224)) squashes non-square images (no crop): left half red, right half blue
        # should stay split exactly down the middle after a 474x592 -> 224x224 resize.
        arr = np.zeros((592, 474, 3), dtype=np.uint8)
        arr[:, :237] = (255, 0, 0)
        arr[:, 237:] = (0, 0, 255)
        out = unnormalize(resnet18.test_transform(Image.fromarray(arr)))
        self.assertGreater(out[0, 112, 50].item(), 0.95)   # left side red
        self.assertGreater(out[2, 112, 174].item(), 0.95)  # right side blue
        # top and bottom rows are still the image (nothing cropped off)
        self.assertGreater(out[0, 0, 50].item(), 0.95)
        self.assertGreater(out[0, 223, 50].item(), 0.95)


class FaceDatasetTests(unittest.TestCase):
    """FaceDataset should turn (path, celebrity) rows into (normalized tensor, class index)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        paths = []
        specs = [("rgb.jpg", "RGB", (200, 0, 0)), ("gray.jpg", "L", 128),
                 ("rgba.png", "RGBA", (0, 200, 0, 50)), ("palette.png", "P", 3)]
        for name, mode, color in specs:
            path = os.path.join(cls.tmp.name, name)
            solid_image(color, (120, 150), mode).save(path)
            paths.append(path)
        cls.rows = np.array([[paths[0], "Brad Pitt"], [paths[1], "Megan Fox"],
                             [paths[2], "Brad Pitt"], [paths[3], "Angelina Jolie"]])
        cls.class_to_idx = {"Angelina Jolie": 0, "Brad Pitt": 1, "Megan Fox": 2}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_length_and_labels(self):
        ds = resnet18.FaceDataset(self.rows, self.class_to_idx, resnet18.test_transform)
        self.assertEqual(len(ds), 4)
        self.assertEqual([ds[i][1] for i in range(4)], [1, 2, 1, 0])
        self.assertTrue(all(isinstance(ds[i][1], int) for i in range(4)))

    def test_every_image_mode_becomes_3_channels(self):
        ds = resnet18.FaceDataset(self.rows, self.class_to_idx, resnet18.test_transform)
        for i in range(len(ds)):
            with self.subTest(path=os.path.basename(ds.paths[i])):
                self.assertEqual(tuple(ds[i][0].shape), (3, 224, 224))

    def test_grayscale_is_copied_to_all_channels(self):
        ds = resnet18.FaceDataset(self.rows, self.class_to_idx, resnet18.test_transform)
        img = unnormalize(ds[1][0])
        self.assertTrue(torch.allclose(img[0], img[1], atol=1e-5))
        self.assertTrue(torch.allclose(img[1], img[2], atol=1e-5))

    def test_unknown_celebrity_raises(self):
        rows = np.array([[self.rows[0, 0], "Not A Celebrity"]])
        with self.assertRaises(KeyError):
            resnet18.FaceDataset(rows, self.class_to_idx, resnet18.test_transform)

    def test_dataloader_batches(self):
        ds = resnet18.FaceDataset(self.rows, self.class_to_idx, resnet18.test_transform)
        images, labels = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
        self.assertEqual(tuple(images.shape), (4, 3, 224, 224))
        self.assertEqual(labels.tolist(), [1, 2, 1, 0])


@unittest.skipUnless(os.path.isdir(DATA_DIR), "dataset not extracted into data/")
class RealDataTests(unittest.TestCase):
    """Run a sample of the actual celebrity images through the dataset + transforms."""

    def test_sample_of_real_images(self):
        celebs = sorted(d for d in os.listdir(DATA_DIR)
                        if os.path.isdir(os.path.join(DATA_DIR, d)) and not d.startswith("."))
        rows = []
        for celeb in celebs:
            files = sorted(glob.glob(os.path.join(DATA_DIR, celeb, "*.jpg")))[:2]
            rows += [[f, celeb] for f in files]
        rows = np.array(rows)
        ds = resnet18.FaceDataset(rows, {c: i for i, c in enumerate(celebs)}, resnet18.test_transform)
        lo = -MEAN.view(3) / STD.view(3) - 1e-4
        hi = (1 - MEAN.view(3)) / STD.view(3) + 1e-4
        for i in range(len(ds)):
            image, label = ds[i]
            with self.subTest(path=os.path.basename(ds.paths[i])):
                self.assertEqual(tuple(image.shape), (3, 224, 224))
                self.assertFalse(torch.isnan(image).any())
                per_channel = image.view(3, -1)
                self.assertTrue((per_channel.min(1).values >= lo).all())
                self.assertTrue((per_channel.max(1).values <= hi).all())
                self.assertEqual(celebs[label], rows[i, 1])


class ResNetEmbedderTests(unittest.TestCase):
    """The pretrained ResNet-18 with its last layer swapped for an embedding + BatchNorm."""

    @classmethod
    def setUpClass(cls):
        cls.config = resnet18.config(device="cpu")
        cls.model = resnet18.build_embedder(cls.config)

    def test_build_embedder_returns_resnet(self):
        self.assertIsInstance(self.model, resnet18.ResNetEmbedder)

    def test_last_layer_replaced(self):
        last = self.model.backbone.fc
        self.assertEqual(last.in_features, 512)
        self.assertEqual(last.out_features, self.config.embedding_dim)
        self.assertEqual(self.model.bn.num_features, self.config.embedding_dim)

    def test_pretrained_features_loaded(self):
        # conv weights should match the ImageNet checkpoint, not a fresh random init
        reference = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.assertTrue(torch.equal(self.model.backbone.conv1.weight, reference.conv1.weight))
        self.assertTrue(torch.equal(self.model.backbone.layer4[1].conv2.weight,
                                    reference.layer4[1].conv2.weight))

    def test_forward_shape(self):
        self.model.train()
        out = self.model(torch.randn(4, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (4, self.config.embedding_dim))
        self.assertFalse(torch.isnan(out).any())

    def test_forward_on_transformed_image(self):
        # end to end: PIL image -> test_transform -> model (eval mode handles batch size 1)
        self.model.eval()
        with torch.no_grad():
            x = resnet18.test_transform(solid_image((120, 90, 60))).unsqueeze(0)
            out = self.model(x)
        self.assertEqual(tuple(out.shape), (1, self.config.embedding_dim))

    def test_batch_of_one_fails_in_train_mode(self):
        # BatchNorm can't compute batch stats from 1 sample: training needs drop_last=True
        # (or a batch size that never leaves a remainder of 1)
        self.model.train()
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 224, 224))

    def test_freeze_features(self):
        frozen = resnet18.build_embedder(resnet18.config(device="cpu", freeze_features=True))
        backbone = frozen.backbone
        conv_params = [p for name, p in backbone.named_parameters() if not name.startswith("fc.")]
        self.assertTrue(conv_params)
        self.assertTrue(all(not p.requires_grad for p in conv_params))
        self.assertTrue(all(p.requires_grad for p in backbone.fc.parameters()))
        self.assertTrue(all(p.requires_grad for p in frozen.bn.parameters()))

    def test_not_frozen_by_default(self):
        self.assertTrue(all(p.requires_grad for p in self.model.parameters()))


class ConfusionMatrixTests(unittest.TestCase):
    """confusion_matrix counts, and the png/csv written by save_confusion_matrix."""

    def test_counts(self):
        mat = resnet18.confusion_matrix(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0]), 3)
        np.testing.assert_array_equal(mat, [[1, 1, 0], [0, 1, 0], [1, 0, 1]])

    def test_png_and_csv_written(self):
        class_to_idx = {"Brad Pitt": 1, "Angelina Jolie": 0, "Robert Downey Jr": 2}
        labels, preds = np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0])
        with tempfile.TemporaryDirectory() as tmp:
            mat = resnet18.save_confusion_matrix(labels, preds, class_to_idx, tmp, title="test")
            with Image.open(os.path.join(tmp, "confusion_matrix.png")) as img:
                self.assertEqual(img.format, "PNG")
                self.assertGreater(img.size[0], 500)
            lines = open(os.path.join(tmp, "confusion_matrix.csv")).read().splitlines()
            self.assertTrue(os.path.exists(os.path.join(tmp, "confusion_summary.txt")))
        # classes come out in class index order, not dict order
        self.assertEqual(lines[0].split(",")[1:], ["Angelina Jolie", "Brad Pitt", "Robert Downey Jr"])
        self.assertEqual(lines[3], "Robert Downey Jr,1,0,1")
        self.assertEqual(mat.sum(), 5)

    def test_most_confused_counts_both_directions(self):
        mat = np.array([[8, 2, 0], [1, 9, 0], [0, 3, 7]])
        pairs = resnet18.most_confused(mat, ["A", "B", "C"])
        self.assertEqual(pairs[0], (3, "A", "B", 2, 1))
        self.assertEqual(pairs[1], (3, "B", "C", 0, 3))
        self.assertEqual(len(pairs), 2)

    def test_summary_written(self):
        mat = np.array([[8, 2, 0], [1, 9, 0], [0, 3, 7]])
        with tempfile.TemporaryDirectory() as tmp:
            path = resnet18.summarize_confusion(mat, ["A", "B", "C"], os.path.join(tmp, "summary.txt"))
            text = open(path).read()
        self.assertIn("overall accuracy: 80.00% (24/30)", text)
        self.assertLess(text.index("C "), text.index("A "))
        self.assertIn("A <-> B: 3", text)

    def test_csv_round_trip(self):
        class_to_idx = {"Brad Pitt": 1, "Angelina Jolie": 0, "Robert Downey Jr": 2}
        labels, preds = np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 2, 0])
        with tempfile.TemporaryDirectory() as tmp:
            mat = resnet18.save_confusion_matrix(labels, preds, class_to_idx, tmp, title="test")
            loaded, names = resnet18.read_confusion_csv(os.path.join(tmp, "confusion_matrix.csv"))
        np.testing.assert_array_equal(loaded, mat)
        self.assertEqual(names, ["Angelina Jolie", "Brad Pitt", "Robert Downey Jr"])

    def test_shape_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            resnet18.plot_confusion_matrix(np.zeros((2, 2)), ["a", "b", "c"], os.path.join(tmp, "x.png"))


if __name__ == "__main__":
    unittest.main()
