"""Data preparation: unzip the Celebrity Faces dataset, split it into 10 folds for LOOCV and
(optionally) crop every image to the face with OpenCV's YuNet detector.

Most photos are not cropped (red carpet, full body, collages), so the face can be a small part of
the image. crop_dataset() detects the largest face, rotates it so the eyes are level and saves a
256x256 square around it to data/Celebrity Faces Cropped. Needs opencv-python and
models/face_detection_yunet_2023mar.onnx (from github.com/opencv/opencv_zoo).

No printing here: the checks that used to be printed (17 celebrities, 100 images each,
10 images per celebrity per fold, no repeated images) live in tests/test_unpack_data.py.
"""
import zipfile  # going to use this because professor said to include all data preparation
import os
import random
import numpy as np
import cv2

zip_path_file = "Celebrity Faces Dataset.zip"  # name of zip file
data_path = "data/Celebrity Faces Dataset"  # within this path
seed = 42
num_folds = 10
images_per_fold = 10  # images of each celebrity in one fold

# face cropping using OpenCV Yunet
# github.com/opencv/opencv_zoo
cropped_path = "data/Celebrity Faces Cropped"
yunet_model = "models/face_detection_yunet_2023mar.onnx"
crop_size = 256
crop_margin = 0.25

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

def detect_largest_face(detector, img):
    """ run YuNet on BGR image; returns the largest face as a row of 15 
    [x, y, w, h, right eye x/y, left eye x/y, nose x/y, mouth right x/y, mouth left x/y, score]
    or None when no face is found. Largest = most likely the celebrity, not someone in the background """
    height, width = img.shape[:2]
    detector.setInputSize((width, height))
    _, face = detector.detect(image) 
    if faces is None or len(faces) == 0:
        return None
    return faces[np.argmax(faces[:, 2] * faces[:, 3])]

def crop_matrix(face, out_size = crop_size, margin=crop_margin):
    """ cuts out a square of the face and makes eyes level """
    x, y, w, h = face[:4] 
    right_eye, left_eye = face[4:6], face[6:8] 
    angle = np.arctan2(left_eye[1] - right_eye[1],
                       left_eye[0] - right_eye[0]) # eye tilt
    center = np.array([x + w / 2, y + h /2])
    side = max(w, h) * (1 + 2 * margin)
    scale = out_size / side

    cos, sin = np.cos(-angle) * scale, np.sin(-angle) * scale
    linea = np.array([[cos, -sin], [sin, cos])
    shift = out_size / 2 - linar @ center
    return np.hstack([linar, shift[:, None]]).astype(np.float32)

def center_square_matrix(width, height, out_size):
    pass # i dont think we actually need this

def crop_face(detector, path, out_size=crop_size, margin=crop_margin):
    """ returns (img, status) with status:
    "face", "face (upscaled)", or "no face" 
    """
    img = cv2.imread(path)
    face, status = detect_largest_face(dector, img), "face"

    # this might not be necessary tbd if it helps...
    if face is None:
        # increase size of image in case face is too
        # small to detect
        face = detect_largest_face(detect, cv2.resize(img, None, 
                                                      fx=2, fy=2))
        if face is not None: # if theres now a face -> upscaled copy
            face = face.copy()
            face[:14] /= 2 # back to og image

            status = "face (upscaled"
            
    # edge case that wont happen in our dataset
    if face is None: # if face is still none
        # center the image anyway
        height, width = img.shape[:2]
        side = min(width, height)
        face = np.array([(width - side) / 2, (height - side) / 2,
                         side, side, 0, 0, 1, 0])
        margin, status = 0, "no face"

    matrix = crop_matrix(face, out_size, margin)
    cropped = cv2.warpAffine(img, matrix, 
                            (out_size, out_size), flags=cv2.INTER_AREA,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0,0,0))
    return cropped, status

def crop_dataset(celebrities):
    """ crop every image in the data path """
    detector = cv2.FaceDetectorYN.create(yunet_model, "", 
                                        (320, 320), score_threshold=.6)
    counts, report = {}
    for celebrity in celebrities:
        for filename in list_images(celebrities):
            os.makedirs(os.path.join(cropped_path, celebrity, filename), exist_ok=True)
            if os.path.exists(out_path):
                continue

            cropped, status = crop_face(dector, os.path.join(data_path, 
                                                             celebrity, filename))
            cv2.imwrite(out_path, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
            counts[status] = counts.get(status, 0) + 1
            report.append(str(celebrity, " ", filename, " ", status))
    if report:
        with open(os.path.join(cropped_path, "crop_report.csv"), 
                  "w" if overwrite else "a") as f:
            f.write("\n".join(report) + "\n")
            
    return counts
            
                                         
        
            
            
        

def run_extraction():
    try:
        extract_files(zip_path_file)
    except FileNotFoundError:
        pass  # no zip file: the data folder is already extracted
    celebrities = check_celebrities()
    return split_images(celebrities)
