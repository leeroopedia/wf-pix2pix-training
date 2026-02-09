"""Helper utility functions for image conversion, DDP setup, and file I/O."""

from __future__ import print_function
import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import torch.distributed as dist


def tensor2im(input_image, imtype=np.uint8):
    """Convert a Tensor array into a numpy image array.

    Args:
        input_image: The input image tensor array.
        imtype: The desired type of the converted numpy array.

    Returns:
        A numpy image array in HWC format with values in [0, 255].
    """
    if not isinstance(input_image, np.ndarray):
        if isinstance(input_image, torch.Tensor):
            image_tensor = input_image.data
        else:
            return input_image
        image_numpy = image_tensor[0].cpu().float().numpy()
        if image_numpy.shape[0] == 1:  # grayscale to RGB
            image_numpy = np.tile(image_numpy, (3, 1, 1))
        image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
    else:
        image_numpy = input_image
    return image_numpy.astype(imtype)


def init_ddp():
    """Initialize Distributed Data Parallel (DDP) if available.

    Returns:
        torch.device for the current process.
    """
    is_ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1

    if is_ddp:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(local_rank)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
    else:
        device = torch.device("cpu")
    print(f"Initialized with device {device}")
    return device


def cleanup_ddp():
    """Destroy the DDP process group if initialized."""
    if dist.is_initialized():
        dist.destroy_process_group()


def save_image(image_numpy, image_path, aspect_ratio=1.0):
    """Save a numpy image to disk.

    Args:
        image_numpy: Input numpy array in HWC format.
        image_path: Output file path.
        aspect_ratio: Aspect ratio adjustment.
    """
    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape

    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    if aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)
    image_pil.save(image_path)


def mkdirs(paths):
    """Create empty directories if they don't exist.

    Args:
        paths: A single path or list of directory paths.
    """
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    """Create a single empty directory if it doesn't exist.

    Args:
        path: Directory path.
    """
    Path(path).mkdir(parents=True, exist_ok=True)
