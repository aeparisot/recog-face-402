"""Image preprocessing for the AlexNet + ArcFace model: resize and normalize every face image.

AlexNet expects 224x224 RGB images normalized with the ImageNet mean and standard deviation,
because that is how its pretrained weights were trained.
"""
from torchvision import transforms

IMAGE_SIZE = (224, 224)

# per-channel (R, G, B) mean and standard deviation of the ImageNet training images
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# used on the 9 training folds
train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    # TODO: add augmentation if it helps, e.g. transforms.RandomHorizontalFlip()
    transforms.ToTensor(),  # PIL image -> tensor with values in [0, 1]
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # (value - mean) / std for each channel
])

# used on the left-out test fold: no augmentation, so results are deterministic
test_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
