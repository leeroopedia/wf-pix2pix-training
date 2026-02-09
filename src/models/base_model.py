"""Abstract base class for all models.

Provides common functionality for training and testing including:
- Network initialization, saving, and loading
- Learning rate scheduling
- DDP (DistributedDataParallel) support
- Loss/visual tracking interfaces
"""

import os
import torch
import torch.distributed as dist
from pathlib import Path
from collections import OrderedDict
from abc import ABC, abstractmethod
from . import networks


class BaseModel(ABC):
    """Abstract base class for models.

    To create a subclass, implement:
        - __init__: Initialize the class; first call BaseModel.__init__(self, opt).
        - set_input: Unpack data from dataset and apply preprocessing.
        - forward: Produce intermediate results.
        - optimize_parameters: Calculate losses, gradients, update weights.
        - modify_commandline_options: (optionally) Add model-specific options.
    """

    def __init__(self, opt):
        """Initialize the BaseModel class.

        Args:
            opt: Stores all experiment flags; needs to be a subclass of BaseOptions.
        """
        self.opt = opt
        self.isTrain = opt.isTrain
        self.save_dir = Path(opt.checkpoints_dir) / opt.name
        self.device = opt.device
        if opt.preprocess != "scale_width":
            torch.backends.cudnn.benchmark = True
        self.loss_names = []
        self.model_names = []
        self.visual_names = []
        self.optimizers = []
        self.image_paths = []
        self.metric = 0  # used for learning rate policy 'plateau'

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add new model-specific options and rewrite default values.

        Args:
            parser: Original option parser.
            is_train: Whether training phase or test phase.

        Returns:
            The modified parser.
        """
        return parser

    @abstractmethod
    def set_input(self, input):
        """Unpack input data from the dataloader and apply preprocessing.

        Args:
            input: Dictionary including the data itself and its metadata.
        """
        pass

    @abstractmethod
    def forward(self):
        """Run forward pass; called by both optimize_parameters and test."""
        pass

    @abstractmethod
    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights."""
        pass

    def setup(self, opt):
        """Load and print networks; create schedulers.

        Args:
            opt: Stores all experiment flags.
        """
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, "net" + name)
                net = networks.init_net(net, opt.init_type, opt.init_gain)

                if not self.isTrain or opt.continue_train:
                    load_suffix = f"iter_{opt.load_iter}" if opt.load_iter > 0 else opt.epoch
                    load_filename = f"{load_suffix}_net_{name}.pth"
                    load_path = self.save_dir / load_filename

                    if isinstance(net, torch.nn.parallel.DistributedDataParallel):
                        net = net.module
                    print(f"loading the model from {load_path}")

                    state_dict = torch.load(load_path, map_location=str(self.device), weights_only=True)
                    if hasattr(state_dict, "_metadata"):
                        del state_dict._metadata
                    for key in list(state_dict.keys()):
                        self.__patch_instance_norm_state_dict(state_dict, net, key.split("."))
                    net.load_state_dict(state_dict)

                net.to(self.device)

                if dist.is_initialized():
                    if self.opt.norm == "syncbatch":
                        raise ValueError(
                            f"For distributed training, opt.norm must be 'syncbatch' or 'inst', "
                            f"but got '{self.opt.norm}'."
                        )
                    net = torch.nn.parallel.DistributedDataParallel(
                        net, device_ids=[self.device.index]
                    )
                    dist.barrier()

                setattr(self, "net" + name, net)

        self.print_networks(opt.verbose)

        if self.isTrain:
            self.schedulers = [
                networks.get_scheduler(optimizer, opt) for optimizer in self.optimizers
            ]

    def eval(self):
        """Make models eval mode during test time."""
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, "net" + name)
                net.eval()

    def test(self):
        """Forward function used in test time.

        Wraps forward() in no_grad() so we don't save intermediate steps for backprop.
        Also calls compute_visuals() for additional visualization results.
        """
        with torch.no_grad():
            self.forward()
            self.compute_visuals()

    def compute_visuals(self):
        """Calculate additional output images for visualization."""
        pass

    def get_image_paths(self):
        """Return image paths used to load current data."""
        return self.image_paths

    def update_learning_rate(self):
        """Update learning rates for all networks; called at end of every epoch."""
        old_lr = self.optimizers[0].param_groups[0]["lr"]
        for scheduler in self.schedulers:
            if self.opt.lr_policy == "plateau":
                scheduler.step(self.metric)
            else:
                scheduler.step()
        lr = self.optimizers[0].param_groups[0]["lr"]
        print(f"learning rate {old_lr:.7f} -> {lr:.7f}")

    def get_current_visuals(self):
        """Return visualization images as an OrderedDict."""
        visual_ret = OrderedDict()
        for name in self.visual_names:
            if isinstance(name, str):
                visual_ret[name] = getattr(self, name)
        return visual_ret

    def get_current_losses(self):
        """Return training losses/errors as an OrderedDict."""
        errors_ret = OrderedDict()
        for name in self.loss_names:
            if isinstance(name, str):
                errors_ret[name] = float(getattr(self, "loss_" + name))
        return errors_ret

    def save_networks(self, epoch):
        """Save all networks to disk, unwrapping DDP/compile wrappers first."""
        if not dist.is_initialized() or dist.get_rank() == 0:
            for name in self.model_names:
                if isinstance(name, str):
                    save_filename = f"{epoch}_net_{name}.pth"
                    save_path = self.save_dir / save_filename
                    net = getattr(self, "net" + name)

                    if hasattr(net, "module"):
                        model_to_save = net.module
                    else:
                        model_to_save = net

                    if hasattr(model_to_save, "_orig_mod"):
                        model_to_save = model_to_save._orig_mod

                    torch.save(model_to_save.state_dict(), save_path)

    def load_networks(self, epoch):
        """Load all networks from disk."""
        for name in self.model_names:
            if isinstance(name, str):
                load_filename = f"{epoch}_net_{name}.pth"
                load_path = self.save_dir / load_filename
                net = getattr(self, "net" + name)

                if isinstance(net, torch.nn.parallel.DistributedDataParallel):
                    net = net.module
                print(f"loading the model from {load_path}")

                state_dict = torch.load(load_path, map_location=str(self.device), weights_only=True)
                if hasattr(state_dict, "_metadata"):
                    del state_dict._metadata
                for key in list(state_dict.keys()):
                    self.__patch_instance_norm_state_dict(state_dict, net, key.split("."))
                net.load_state_dict(state_dict)

        if dist.is_initialized():
            dist.barrier()

    def __patch_instance_norm_state_dict(self, state_dict, module, keys, i=0):
        """Fix InstanceNorm checkpoints incompatibility (prior to 0.4)."""
        key = keys[i]
        if i + 1 == len(keys):
            if module.__class__.__name__.startswith("InstanceNorm") and (
                key == "running_mean" or key == "running_var"
            ):
                if getattr(module, key) is None:
                    state_dict.pop(".".join(keys))
            if module.__class__.__name__.startswith("InstanceNorm") and (
                key == "num_batches_tracked"
            ):
                state_dict.pop(".".join(keys))
        else:
            self.__patch_instance_norm_state_dict(
                state_dict, getattr(module, key), keys, i + 1
            )

    def print_networks(self, verbose):
        """Print the total number of parameters in the network.

        Args:
            verbose: If True, also print the network architecture.
        """
        print("---------- Networks initialized -------------")
        for name in self.model_names:
            if isinstance(name, str):
                net = getattr(self, "net" + name)
                num_params = sum(param.numel() for param in net.parameters())
                if verbose:
                    print(net)
                print(f"[Network {name}] Total number of parameters : {num_params / 1e6:.3f} M")
        print("-----------------------------------------------")

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requires_grad for all the networks to avoid unnecessary computations.

        Args:
            nets: A network or list of networks.
            requires_grad: Whether the networks require gradients.
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
