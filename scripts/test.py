#!/usr/bin/env python3
"""Test a trained pix2pix model and generate result images.

Loads a saved model from checkpoints and runs inference on the test set,
saving results to an HTML gallery for visual inspection.

Usage:
    python scripts/test.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA
    python scripts/test.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA --eval
    python scripts/test.py --help
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.training.options import TestOptions
from src.data import create_dataset
from src.models import create_model
from src.training.visualizer import save_images
from src.utils import html_gallery

try:
    import wandb
except ImportError:
    print('Warning: wandb package cannot be found. The option "--use_wandb" will result in error.')


def main():
    opt = TestOptions().parse()
    opt.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Hard-code parameters for test
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True

    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)

    # Create results website
    web_dir = Path(opt.results_dir) / opt.name / f"{opt.phase}_{opt.epoch}"
    if opt.load_iter > 0:
        web_dir = Path(f"{web_dir}_iter{opt.load_iter}")
    print(f"creating web directory {web_dir}")
    webpage = html_gallery.HTML(web_dir, f"Experiment = {opt.name}, Phase = {opt.phase}, Epoch = {opt.epoch}")

    if opt.eval:
        model.eval()

    for i, data in enumerate(dataset):
        if i >= opt.num_test:
            break
        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        img_path = model.get_image_paths()
        if i % 5 == 0:
            print(f"processing ({i:04d})-th image... {img_path}")
        save_images(webpage, visuals, img_path, aspect_ratio=opt.aspect_ratio, width=opt.display_winsize)

    webpage.save()
    print(f"Results saved to {web_dir}")


if __name__ == "__main__":
    main()
