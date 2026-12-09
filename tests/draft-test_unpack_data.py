"""Checks for the data preparation in drafts/draft-unpack_data.py.

These replace the print statements that used to be in unpack_data.py. Each check comes from
Final.pdf, Code part 1 (Data preparation):
  - 17 classes (celebrities), each with 100 face images
  - split the data into 10 folds, each fold has 10 face images of each identity
  - train on 9 folds (9 * 10 * 17 = 1530 images), test on 1 fold (1 * 10 * 17 = 170 images)
  - repeat until every fold has been tested (LOOCV)
and from the grading policy: results must be repeatable, so the split must be the same every run.

Run from anywhere:
    .venv/bin/python tests/draft-test_unpack_data.py -v
"""
import contextlib
import importlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "drafts"))
unpack_data = importlib.import_module("draft-unpack_data")  # hyphen needs importlib

NUM_CELEBRITIES = 17
IMAGES_PER_CELEBRITY = 100
NUM_FOLDS = 10
IMAGES_PER_FOLD_PER_CELEBRITY = 10
FOLD_SIZE = NUM_CELEBRITIES * IMAGES_PER_FOLD_PER_CELEBRITY  # 170
TRAIN_SIZE = (NUM_FOLDS - 1) * FOLD_SIZE  # 1530
TOTAL = NUM_CELEBRITIES * IMAGES_PER_CELEBRITY  # 1700

_old_cwd = None


def setUpModule():
    # data_path is relative ("data/..."), so run from the project folder like the real code does
    global _old_cwd
    _old_cwd = os.getcwd()
    os.chdir(PROJECT_DIR)
    if not os.path.isdir(unpack_data.data_path):
        raise unittest.SkipTest("dataset not extracted into data/")


def tearDownModule():
    os.chdir(_old_cwd)


class DatasetTests(unittest.TestCase):
    """The extracted dataset: 17 celebrities x 100 images."""

    @classmethod
    def setUpClass(cls):
        cls.celebrities = unpack_data.check_celebrities()

    def test_17_celebrities(self):
        self.assertEqual(len(self.celebrities), NUM_CELEBRITIES)

    def test_celebrities_sorted_and_unique(self):
        self.assertEqual(self.celebrities.tolist(), sorted(set(self.celebrities.tolist())))

    def test_no_hidden_folders(self):
        self.assertFalse(any(name.startswith(".") for name in self.celebrities))

    def test_100_images_each(self):
        counts = unpack_data.check_images(self.celebrities)
        for celebrity, count in zip(self.celebrities, counts):
            with self.subTest(celebrity=celebrity):
                self.assertEqual(count, IMAGES_PER_CELEBRITY)
        self.assertEqual(counts.sum(), TOTAL)

    def test_every_image_opens(self):
        for celebrity in self.celebrities:
            for name in unpack_data.list_images(celebrity):
                path = os.path.join(unpack_data.data_path, celebrity, name)
                with self.subTest(path=path):
                    with Image.open(path) as image:
                        image.verify()  # raises if the file is broken


class FoldTests(unittest.TestCase):
    """The 10 folds returned by run_extraction()."""

    @classmethod
    def setUpClass(cls):
        cls.celebrities = unpack_data.check_celebrities()
        cls.folds = unpack_data.run_extraction()

    def test_shape(self):
        # 10 folds x 170 images x (image_path, celebrity)
        self.assertEqual(self.folds.shape, (NUM_FOLDS, FOLD_SIZE, 2))

    def test_each_fold_has_10_images_of_each_celebrity(self):
        for k in range(NUM_FOLDS):
            names, counts = np.unique(self.folds[k][:, 1], return_counts=True)
            with self.subTest(fold=k + 1):
                self.assertEqual(names.tolist(), self.celebrities.tolist())
                self.assertTrue((counts == IMAGES_PER_FOLD_PER_CELEBRITY).all())

    def test_no_image_used_twice(self):
        # 1700 different images, so the folds don't overlap
        paths = self.folds[:, :, 0].ravel()
        self.assertEqual(paths.size, TOTAL)
        self.assertEqual(np.unique(paths).size, TOTAL)

    def test_folds_cover_the_whole_dataset(self):
        expected = {os.path.join(unpack_data.data_path, c, name)
                    for c in self.celebrities for name in unpack_data.list_images(c)}
        self.assertEqual(set(self.folds[:, :, 0].ravel()), expected)

    def test_label_matches_folder(self):
        for path, label in self.folds.reshape(-1, 2):
            self.assertEqual(os.path.basename(os.path.dirname(path)), label)

    def test_paths_exist(self):
        for path in self.folds[:, :, 0].ravel():
            self.assertTrue(os.path.isfile(path), path)

    def test_split_is_repeatable(self):
        # same folds on every call, so reported results can be reproduced
        self.assertTrue(np.array_equal(self.folds, unpack_data.run_extraction()))

    def test_fold_is_not_just_the_first_images_of_each_folder(self):
        # images are shuffled before splitting, not taken in file-name order
        first_fold = set(self.folds[0][:, 0])
        in_order = {os.path.join(unpack_data.data_path, c, name)
                    for c in self.celebrities
                    for name in unpack_data.list_images(c)[:IMAGES_PER_FOLD_PER_CELEBRITY]}
        self.assertNotEqual(first_fold, in_order)


class LOOCVTests(unittest.TestCase):
    """Every round: train on 9 folds, test on the one left out."""

    @classmethod
    def setUpClass(cls):
        cls.folds = unpack_data.run_extraction()

    def test_each_round(self):
        for k in range(NUM_FOLDS):
            test = self.folds[k]
            train = np.concatenate([self.folds[j] for j in range(NUM_FOLDS) if j != k])
            with self.subTest(left_out_fold=k + 1):
                self.assertEqual(len(train), TRAIN_SIZE)  # 9 * 10 * 17 = 1530
                self.assertEqual(len(test), FOLD_SIZE)  # 1 * 10 * 17 = 170
                self.assertFalse(set(train[:, 0]) & set(test[:, 0]))  # no test image in training
                _, train_counts = np.unique(train[:, 1], return_counts=True)
                self.assertTrue((train_counts == (NUM_FOLDS - 1) * IMAGES_PER_FOLD_PER_CELEBRITY).all())

    def test_every_image_tested_exactly_once(self):
        tested = np.concatenate([self.folds[k][:, 0] for k in range(NUM_FOLDS)])
        self.assertEqual(tested.size, TOTAL)
        self.assertEqual(np.unique(tested).size, TOTAL)


class NoPrintTests(unittest.TestCase):
    def test_run_extraction_prints_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            unpack_data.run_extraction()
        self.assertEqual(out.getvalue(), "")


class HiddenFolderTests(unittest.TestCase):
    """check_celebrities() on a small fake dataset."""

    def test_skips_hidden_folders_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["Zed", "Amy", ".ipynb_checkpoints"]:
                os.makedirs(os.path.join(tmp, name))
            open(os.path.join(tmp, ".DS_Store"), "w").close()
            open(os.path.join(tmp, "notes.txt"), "w").close()
            old_path = unpack_data.data_path
            unpack_data.data_path = tmp
            try:
                self.assertEqual(unpack_data.check_celebrities().tolist(), ["Amy", "Zed"])
            finally:
                unpack_data.data_path = old_path


class CropGeometryTests(unittest.TestCase):
    """crop_matrix: pure math, no detector needed."""

    @staticmethod
    def apply(matrix, point):
        return matrix[:, :2] @ np.asarray(point, dtype=np.float64) + matrix[:, 2]

    @staticmethod
    def face(x, y, w, h, right_eye, left_eye):
        return np.array([x, y, w, h, *right_eye, *left_eye] + [0] * 6 + [0.9], dtype=np.float32)

    def test_tilted_eyes_come_out_level(self):
        for tilt_deg in (-30, -10, 0, 15, 40):
            with self.subTest(tilt=tilt_deg):
                t = np.radians(tilt_deg)
                center = np.array([200.0, 150.0])
                offset = 30 * np.array([np.cos(t), np.sin(t)])
                face = self.face(150, 100, 100, 100, center - offset, center + offset)
                m = unpack_data.crop_matrix(face, out_size=256, margin=0.25)
                right, left = self.apply(m, center - offset), self.apply(m, center + offset)
                self.assertAlmostEqual(right[1], left[1], places=3)  # same height
                self.assertLess(right[0], left[0])  # person's right eye stays on the image left

    def test_face_box_lands_in_the_middle_with_margin(self):
        face = self.face(100, 50, 80, 80, (120, 80), (160, 80))  # level eyes
        m = unpack_data.crop_matrix(face, out_size=256, margin=0.25)
        np.testing.assert_allclose(self.apply(m, (140, 90)), (128, 128), atol=1e-3)  # box center
        # the box (80 px) is 1 / (1 + 2 * 0.25) of the crop, so its corners sit at 256/6 from the edges
        edge = 256 * 0.25 / 1.5
        np.testing.assert_allclose(self.apply(m, (100, 50)), (edge, edge), atol=1e-3)
        np.testing.assert_allclose(self.apply(m, (180, 130)), (256 - edge, 256 - edge), atol=1e-3)

    def test_center_square_fallback(self):
        # the no-face fallback in crop_face: a centered square box with level eyes and no margin
        m = unpack_data.crop_matrix(self.face(0, 59, 474, 474, (0, 0), (1, 0)), out_size=256, margin=0)  # tall photo
        np.testing.assert_allclose(self.apply(m, (237, 296)), (128, 128), atol=1e-3)
        np.testing.assert_allclose(self.apply(m, (0, 59)), (0, 0), atol=1e-3)  # square starts 59 px down
        np.testing.assert_allclose(self.apply(m, (474, 533)), (256, 256), atol=1e-3)


@unittest.skipUnless(os.path.exists(os.path.join(PROJECT_DIR, "models", "face_detection_yunet_2023mar.onnx")),
                     "YuNet model not downloaded into models/")
class IsCroppedTests(unittest.TestCase):
    """is_cropped / missing_crops on a tiny fake dataset in a temp folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.full = os.path.join(self.tmp.name, "full")
        self.crops = os.path.join(self.tmp.name, "crops")
        for celeb in ("A", "B"):
            os.makedirs(os.path.join(self.full, celeb))
            for name in ("1.jpg", "2.jpg"):
                Image.new("RGB", (8, 8)).save(os.path.join(self.full, celeb, name))
        patcher = mock.patch.multiple(unpack_data, data_path=self.full, cropped_path=self.crops)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.celebrities = unpack_data.check_celebrities()

    def add_crop(self, celeb, name):
        os.makedirs(os.path.join(self.crops, celeb), exist_ok=True)
        Image.new("RGB", (8, 8)).save(os.path.join(self.crops, celeb, name))

    def test_no_crop_folder(self):
        self.assertFalse(unpack_data.is_cropped(self.celebrities))
        self.assertEqual(len(unpack_data.missing_crops(self.celebrities)), 4)

    def test_partly_cropped(self):
        self.add_crop("A", "1.jpg")
        self.add_crop("A", "2.jpg")
        self.add_crop("B", "1.jpg")
        self.assertFalse(unpack_data.is_cropped(self.celebrities))
        self.assertEqual(unpack_data.missing_crops(self.celebrities), [("B", "2.jpg")])

    def test_fully_cropped(self):
        for celeb in ("A", "B"):
            for name in ("1.jpg", "2.jpg"):
                self.add_crop(celeb, name)
        self.assertTrue(unpack_data.is_cropped(self.celebrities))

    def test_fully_cropped_skips_the_detector(self):
        for celeb in ("A", "B"):
            for name in ("1.jpg", "2.jpg"):
                self.add_crop(celeb, name)
        with mock.patch.object(unpack_data, "crop_dataset") as crop, \
             mock.patch.object(unpack_data, "split_images", return_value=np.empty((0, 0, 2), dtype=str)):
            unpack_data.run_extraction(cropped=True)
        crop.assert_not_called()


class CroppedFoldTests(unittest.TestCase):
    """run_extraction(cropped=True): same folds, paths swapped to the 256x256 face crops."""

    @classmethod
    def setUpClass(cls):
        cls.full = unpack_data.run_extraction()
        cls.cropped = unpack_data.run_extraction(cropped=True)  # crops on the first run (~30 s)

    def test_same_images_and_labels_in_the_same_folds(self):
        np.testing.assert_array_equal(self.full[:, :, 1], self.cropped[:, :, 1])
        swapped = np.char.replace(self.full[:, :, 0], unpack_data.data_path, unpack_data.cropped_path)
        np.testing.assert_array_equal(swapped, self.cropped[:, :, 0])

    def test_every_crop_exists_and_is_square(self):
        for path in self.cropped[:, :, 0].ravel():
            self.assertTrue(os.path.exists(path), path)
        for path in self.cropped[::3, ::17, 0].ravel():  # sample: opening all 1700 is slow
            with Image.open(path) as img:
                self.assertEqual(img.size, (unpack_data.crop_size, unpack_data.crop_size))

    def test_full_folds_unchanged(self):
        self.assertTrue(all(p.startswith(unpack_data.data_path + os.sep) for p in self.full[:, :, 0].ravel()))


if __name__ == "__main__":
    unittest.main()
