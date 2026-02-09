"""Image folder utilities for loading images from directories and subdirectories."""

import torch.utils.data as data
from pathlib import Path
from PIL import Image

IMG_EXTENSIONS = [
    ".jpg", ".JPG", ".jpeg", ".JPEG",
    ".png", ".PNG", ".ppm", ".PPM",
    ".bmp", ".BMP", ".tif", ".TIF",
    ".tiff", ".TIFF",
]


def is_image_file(filename: str) -> bool:
    """Check if a filename has a recognized image extension."""
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir: str, max_dataset_size: float = float("inf")) -> list:
    """Recursively find all image files in a directory.

    Args:
        dir: Path to the directory.
        max_dataset_size: Maximum number of images to return.

    Returns:
        Sorted list of image file paths.
    """
    images = []
    dir_path = Path(dir)
    assert dir_path.is_dir(), f"{dir} is not a valid directory"

    for path in sorted(dir_path.rglob("*")):
        if path.is_file() and is_image_file(path.name):
            images.append(str(path))
    return images[:min(max_dataset_size, len(images))]


def default_loader(path: str):
    """Load an image as RGB."""
    return Image.open(path).convert("RGB")


class ImageFolder(data.Dataset):
    """A generic image folder dataset."""

    def __init__(self, root, transform=None, return_paths=False, loader=default_loader):
        imgs = make_dataset(root)
        if len(imgs) == 0:
            raise RuntimeError(
                f"Found 0 images in: {root}\n"
                f"Supported image extensions are: {','.join(IMG_EXTENSIONS)}"
            )
        self.root = root
        self.imgs = imgs
        self.transform = transform
        self.return_paths = return_paths
        self.loader = loader

    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.return_paths:
            return img, path
        else:
            return img

    def __len__(self):
        return len(self.imgs)
