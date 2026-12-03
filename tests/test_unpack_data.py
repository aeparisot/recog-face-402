"""
Final.pdf, Code part 1 (Data preparation):
  - 17 classes (celebrities), each with 100 face images
  - split the data into 10 folds, each fold has 10 face images of each identity
  - train on 9 folds (9 * 10 * 17 = 1530 images), test on 1 fold (1 * 10 * 17 = 170 images)
  - repeat until every fold has been tested (LOOCV)
and from the grading policy: results must be repeatable, so the split must be the same every run.

Run from anywhere:
    .venv/bin/python tests/test_unpack_data.py -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
import unpack_data  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
