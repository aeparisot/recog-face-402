"""
image processing for AlexNet
"""

from torchvision import transforms

img_dim =(224, 224)
imgnet_mean = [0.485, 0.456, 0.406]
imgnet_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(img_dim),
    transforms.ToTensor(), # pil image -> tensor
    transforms.Normalize(imgnet_mean, imgnet_std),])

test_transform = transforms.Compose([
    transforms.Resize(img_dim),
    transforms.ToTensor(),
    transforms.Normalize(imgnet_mean, imgnet_std),])