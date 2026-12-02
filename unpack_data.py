"""Data preparation: unzip the Celebrity Faces dataset and split it into 10 folds for LOOCV.

No printing here: the checks that used to be printed (17 celebrities, 100 images each,
10 images per celebrity per fold, no repeated images) live in tests/test_unpack_data.py.
"""
import zipfile  # going to use this because professor said to include all data preparation
import os
import random
import numpy as np

zip_path_file = "Celebrity Faces Dataset.zip"  # name of zip file
data_path = "data/Celebrity Faces Dataset"  # within this path
seed = 42
num_folds = 10
images_per_fold = 10  # images of each celebrity in one fold


def extract_files(zip_path):
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall("data")  # extracting the data folder out


def check_celebrities():
    names = np.array(os.listdir(data_path), dtype=str)  # all items in the data folder
    is_folder = np.array([os.path.isdir(os.path.join(data_path, name)) for name in names], dtype=bool)
    is_folder &= ~np.char.startswith(names, ".")  # skip hidden folders like .ipynb_checkpoints
    celebrities = np.sort(names[is_folder])  # sorted so the class order is always the same
    return celebrities


def list_images(celebrity):
    """sorted .jpg/.jpeg file names for one celebrity"""
    files = np.array(os.listdir(os.path.join(data_path, celebrity)), dtype=str)
    lowered = np.char.lower(files)
    is_image = np.char.endswith(lowered, ".jpg") | np.char.endswith(lowered, ".jpeg")
    return np.sort(files[is_image])


def check_images(celebrities):
    """number of images for each celebrity (should be 100 each, 1700 total)"""
    return np.array([len(list_images(celebrity)) for celebrity in celebrities], dtype=int)


def split_images(celebrities):
    # own random generator so the folds are the same every time this is called,
    # not only the first time in a run (same seed and order as before, so folds are unchanged)
    rng = random.Random(seed)
    per_celebrity = num_folds * images_per_fold
    path_blocks = []  # each celebrity gives a (10 folds x 10 images) block of paths

    for celebrity in celebrities:
        folder_path = os.path.join(data_path, celebrity)  # where to find the images for the given celebrity
        image_filename = list_images(celebrity)
        rng.shuffle(image_filename)  # shuffling the images
        image_paths = np.char.add(folder_path + os.sep, image_filename[:per_celebrity])  # full path for each image
        path_blocks.append(image_paths.reshape(num_folds, images_per_fold))  # row k is fold k

    fold_paths = np.concatenate(path_blocks, axis=1)  # shape (10, 170)
    fold_labels = np.tile(np.repeat(celebrities, images_per_fold), (num_folds, 1))  # matching celebrity for each path
    folds = np.stack([fold_paths, fold_labels], axis=-1)  # shape (10, 170, 2): each entry is (image_path, celebrity)
    return folds


def run_extraction():
    try:
        extract_files(zip_path_file)
    except FileNotFoundError:
        pass  # no zip file: the data folder is already extracted
    celebrities = check_celebrities()
    return split_images(celebrities)
