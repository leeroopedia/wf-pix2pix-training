"""Data loading and preprocessing package.

Handles multi-threaded data loading with DDP (DistributedDataParallel) support.
Datasets are dynamically imported based on the --dataset_mode command-line flag.
"""

import os
import importlib
import torch.utils.data
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from src.data.base_dataset import BaseDataset


def find_dataset_using_name(dataset_name: str):
    """Import the module "src.data.[dataset_name]_dataset" and return the class.

    The class must be a subclass of BaseDataset and its name (case-insensitive)
    must match dataset_name (with underscores removed) + "dataset".

    Args:
        dataset_name: Name of the dataset mode (e.g. 'aligned').

    Returns:
        The dataset class.
    """
    dataset_filename = "src.data." + dataset_name + "_dataset"
    datasetlib = importlib.import_module(dataset_filename)

    dataset = None
    target_dataset_name = dataset_name.replace("_", "") + "dataset"
    for name, cls in datasetlib.__dict__.items():
        if name.lower() == target_dataset_name.lower() and issubclass(cls, BaseDataset):
            dataset = cls

    if dataset is None:
        raise NotImplementedError(
            f"In {dataset_filename}.py, there should be a subclass of BaseDataset "
            f"with class name that matches {target_dataset_name} in lowercase."
        )
    return dataset


def get_option_setter(dataset_name: str):
    """Return the static method <modify_commandline_options> of the dataset class."""
    dataset_class = find_dataset_using_name(dataset_name)
    return dataset_class.modify_commandline_options


def create_dataset(opt):
    """Create a dataset given the option.

    Args:
        opt: Parsed option namespace containing dataset configuration.

    Returns:
        A CustomDatasetDataLoader instance.
    """
    data_loader = CustomDatasetDataLoader(opt)
    dataset = data_loader.load_data()
    return dataset


class CustomDatasetDataLoader:
    """Wrapper class that performs multi-threaded data loading with optional DDP sampling."""

    def __init__(self, opt):
        """Initialize the data loader.

        Args:
            opt: Parsed option namespace.
        """
        self.opt = opt
        dataset_class = find_dataset_using_name(opt.dataset_mode)
        self.dataset = dataset_class(opt)
        print(f"dataset [{type(self.dataset).__name__}] was created")

        if "LOCAL_RANK" in os.environ:
            print(f'create DDP sampler on rank {int(os.environ["LOCAL_RANK"])}')
            self.sampler = DistributedSampler(self.dataset, shuffle=not opt.serial_batches)
            shuffle = False
        else:
            self.sampler = None
            shuffle = not opt.serial_batches

        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            shuffle=shuffle,
            sampler=self.sampler,
            num_workers=int(opt.num_threads),
        )

    def load_data(self):
        return self

    def __len__(self):
        """Return the number of data in the dataset."""
        return min(len(self.dataset), self.opt.max_dataset_size)

    def __iter__(self):
        """Return a batch of data."""
        for i, data in enumerate(self.dataloader):
            if i * self.opt.batch_size >= self.opt.max_dataset_size:
                break
            yield data

    def set_epoch(self, epoch):
        """Set epoch for DistributedSampler to ensure proper shuffling."""
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)
