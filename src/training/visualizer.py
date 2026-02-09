"""Visualization utilities for training progress and result display.

Supports:
- HTML gallery generation for training/test results
- Weights & Biases (wandb) integration for experiment tracking
- Loss logging to disk and console
- DDP-aware (only rank 0 saves/logs)
"""

import os
import time
import numpy as np
import ntpath
from pathlib import Path
from src.utils import helpers, html_gallery

try:
    import wandb
except ImportError:
    wandb = None

import torch.distributed as dist


def save_images(webpage, visuals, image_path, aspect_ratio=1.0, width=256):
    """Save images to the disk and add them to the HTML webpage.

    Args:
        webpage: HTML class instance for the webpage.
        visuals: OrderedDict of (name, image tensor/numpy) pairs.
        image_path: String used to create image paths.
        aspect_ratio: Aspect ratio of saved images.
        width: Display width for images.
    """
    image_dir = webpage.get_image_dir()
    name = Path(image_path[0]).stem

    webpage.add_header(name)
    ims, txts, links = [], [], []
    for label, im_data in visuals.items():
        im = helpers.tensor2im(im_data)
        image_name = f"{name}_{label}.png"
        save_path = image_dir / image_name
        helpers.save_image(im, save_path, aspect_ratio=aspect_ratio)
        ims.append(image_name)
        txts.append(label)
        links.append(image_name)
    webpage.add_images(ims, txts, links, width=width)


class Visualizer:
    """Handles display/saving of images and printing/saving of logging information.

    Uses wandb for logging (optional) and the 'dominate' library via HTML for
    creating HTML files with images.
    """

    def __init__(self, opt):
        """Initialize the Visualizer.

        Args:
            opt: Stores all experiment flags.
        """
        self.opt = opt
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        self.saved = False
        self.use_wandb = opt.use_wandb
        self.current_epoch = 0

        if self.use_wandb and wandb is not None:
            if not dist.is_initialized() or dist.get_rank() == 0:
                self.wandb_project_name = getattr(opt, "wandb_project_name", "CycleGAN-and-pix2pix")
                self.wandb_run = (
                    wandb.init(project=self.wandb_project_name, name=opt.name, config=opt)
                    if not wandb.run
                    else wandb.run
                )
                self.wandb_run._label(repo="CycleGAN-and-pix2pix")
            else:
                self.wandb_run = None
        else:
            self.use_wandb = False

        if self.use_html:
            self.web_dir = Path(opt.checkpoints_dir) / opt.name / "web"
            self.img_dir = self.web_dir / "images"
            print(f"create web directory {self.web_dir}...")
            helpers.mkdirs([self.web_dir, self.img_dir])

        self.log_name = Path(opt.checkpoints_dir) / opt.name / "loss_log.txt"
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write(f"================ Training Loss ({now}) ================\n")

    def reset(self):
        """Reset the saved status."""
        self.saved = False

    def display_current_results(self, visuals, epoch: int, total_iters: int, save_result=False):
        """Save current results to wandb and HTML file."""
        if "LOCAL_RANK" in os.environ and dist.is_initialized() and dist.get_rank() != 0:
            return

        if self.use_wandb:
            ims_dict = {}
            for label, image in visuals.items():
                image_numpy = helpers.tensor2im(image)
                wandb_image = wandb.Image(image_numpy, caption=f"{label} - Step {total_iters}")
                ims_dict[f"results/{label}"] = wandb_image
            self.wandb_run.log(ims_dict, step=total_iters)

        if self.use_html and (save_result or not self.saved):
            self.saved = True
            for label, image in visuals.items():
                image_numpy = helpers.tensor2im(image)
                img_path = self.img_dir / f"epoch{epoch:03d}_{label}.png"
                helpers.save_image(image_numpy, img_path)

            webpage = html_gallery.HTML(self.web_dir, f"Experiment name = {self.name}", refresh=1)
            for n in range(epoch, 0, -1):
                webpage.add_header(f"epoch [{n}]")
                ims, txts, links = [], [], []
                for label, image in visuals.items():
                    img_path = f"epoch{n:03d}_{label}.png"
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    def plot_current_losses(self, total_iters, losses):
        """Log current losses to wandb.

        Args:
            total_iters: Current total training iteration.
            losses: OrderedDict of (name, float) loss pairs.
        """
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        if self.use_wandb:
            self.wandb_run.log(losses, step=total_iters)

    def print_current_losses(self, epoch, iters, losses, t_comp, t_data):
        """Print current losses to console and save to disk.

        Args:
            epoch: Current epoch.
            iters: Current training iteration within the epoch.
            losses: OrderedDict of (name, float) loss pairs.
            t_comp: Computational time per data point.
            t_data: Data loading time per data point.
        """
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        message = f"[Rank {local_rank}] (epoch: {epoch}, iters: {iters}, time: {t_comp:.3f}, data: {t_data:.3f}) "
        for k, v in losses.items():
            message += f", {k}: {v:.3f}"
        message += "\n"
        print(message)

        if local_rank == 0:
            with open(self.log_name, "a") as log_file:
                log_file.write(f"{message}\n")
