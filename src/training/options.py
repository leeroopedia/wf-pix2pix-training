"""Command-line option parsing for training and testing.

Provides BaseOptions (shared), TrainOptions, and TestOptions classes that handle
argument parsing, model/dataset-specific option injection, and option printing/saving.
"""

import argparse
from pathlib import Path
from src.utils.helpers import mkdirs
import src.models as models
import src.data as data


class BaseOptions:
    """Defines options used during both training and test time.

    Also gathers additional options from model and dataset classes via
    their modify_commandline_options() static methods.
    """

    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        """Define the common options used in both training and test.

        Args:
            parser: argparse.ArgumentParser instance.

        Returns:
            The parser with added arguments.
        """
        # Basic parameters
        parser.add_argument("--dataroot", required=True, help="path to images (should have subfolders train, test, etc)")
        parser.add_argument("--name", type=str, default="experiment_name", help="name of the experiment (determines where to store samples and models)")
        parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints", help="models are saved here")
        # Model parameters
        parser.add_argument("--model", type=str, default="pix2pix", help="chooses which model to use [pix2pix]")
        parser.add_argument("--input_nc", type=int, default=3, help="# of input image channels: 3 for RGB, 1 for grayscale")
        parser.add_argument("--output_nc", type=int, default=3, help="# of output image channels: 3 for RGB, 1 for grayscale")
        parser.add_argument("--ngf", type=int, default=64, help="# of gen filters in the last conv layer")
        parser.add_argument("--ndf", type=int, default=64, help="# of discrim filters in the first conv layer")
        parser.add_argument("--netD", type=str, default="basic", help="discriminator architecture [basic | n_layers | pixel]")
        parser.add_argument("--netG", type=str, default="resnet_9blocks", help="generator architecture [resnet_9blocks | resnet_6blocks | unet_256 | unet_128]")
        parser.add_argument("--n_layers_D", type=int, default=3, help="only used if netD==n_layers")
        parser.add_argument("--norm", type=str, default="instance", help="normalization type [instance | batch | none | syncbatch]")
        parser.add_argument("--init_type", type=str, default="normal", help="network initialization [normal | xavier | kaiming | orthogonal]")
        parser.add_argument("--init_gain", type=float, default=0.02, help="scaling factor for normal, xavier and orthogonal")
        parser.add_argument("--no_dropout", action="store_true", help="no dropout for the generator")
        # Dataset parameters
        parser.add_argument("--dataset_mode", type=str, default="aligned", help="chooses how datasets are loaded [aligned]")
        parser.add_argument("--direction", type=str, default="AtoB", help="AtoB or BtoA")
        parser.add_argument("--serial_batches", action="store_true", help="if true, takes images in order; otherwise randomly")
        parser.add_argument("--num_threads", default=4, type=int, help="# threads for loading data")
        parser.add_argument("--batch_size", type=int, default=1, help="input batch size")
        parser.add_argument("--load_size", type=int, default=286, help="scale images to this size")
        parser.add_argument("--crop_size", type=int, default=256, help="then crop to this size")
        parser.add_argument("--max_dataset_size", type=int, default=float("inf"), help="maximum number of samples allowed per dataset")
        parser.add_argument("--preprocess", type=str, default="resize_and_crop", help="scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]")
        parser.add_argument("--no_flip", action="store_true", help="if specified, do not flip the images for data augmentation")
        parser.add_argument("--display_winsize", type=int, default=256, help="display window size for HTML")
        # Additional parameters
        parser.add_argument("--epoch", type=str, default="latest", help="which epoch to load? set to latest to use latest cached model")
        parser.add_argument("--load_iter", type=int, default=0, help="which iteration to load? if load_iter > 0, load models by iter_[load_iter]")
        parser.add_argument("--verbose", action="store_true", help="if specified, print more debugging information")
        parser.add_argument("--suffix", default="", type=str, help="customized suffix: opt.name = opt.name + suffix")
        # Wandb parameters
        parser.add_argument("--use_wandb", action="store_true", help="if specified, then init wandb logging")
        parser.add_argument("--wandb_project_name", type=str, default="CycleGAN-and-pix2pix", help="specify wandb project name")
        self.initialized = True
        return parser

    def gather_options(self):
        """Initialize parser with basic options, then add model/dataset-specific options."""
        if not self.initialized:
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)

        opt, _ = parser.parse_known_args()

        model_name = opt.model
        model_option_setter = models.get_option_setter(model_name)
        parser = model_option_setter(parser, self.isTrain)
        opt, _ = parser.parse_known_args()

        dataset_name = opt.dataset_mode
        dataset_option_setter = data.get_option_setter(dataset_name)
        parser = dataset_option_setter(parser, self.isTrain)

        self.parser = parser
        return parser.parse_args()

    def print_options(self, opt):
        """Print and save options to disk."""
        message = ""
        message += "----------------- Options ---------------\n"
        for k, v in sorted(vars(opt).items()):
            comment = ""
            default = self.parser.get_default(k)
            if v != default:
                comment = f"\t[default: {default}]"
            message += f"{str(k):>25}: {str(v):<30}{comment}\n"
        message += "----------------- End -------------------"
        print(message)

        expr_dir = Path(opt.checkpoints_dir) / opt.name
        mkdirs(expr_dir)
        file_name = expr_dir / f"{opt.phase}_opt.txt"
        with open(file_name, "wt") as opt_file:
            opt_file.write(message)
            opt_file.write("\n")

    def parse(self):
        """Parse options, create checkpoints directory, and return options namespace."""
        opt = self.gather_options()
        opt.isTrain = self.isTrain

        if opt.suffix:
            suffix = ("_" + opt.suffix.format(**vars(opt))) if opt.suffix != "" else ""
            opt.name = opt.name + suffix

        self.print_options(opt)
        self.opt = opt
        return self.opt


class TrainOptions(BaseOptions):
    """Training-specific options extending BaseOptions."""

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        # Visualization parameters
        parser.add_argument("--display_freq", type=int, default=400, help="frequency of showing training results on screen")
        parser.add_argument("--update_html_freq", type=int, default=1000, help="frequency of saving training results to html")
        parser.add_argument("--print_freq", type=int, default=100, help="frequency of showing training results on console")
        parser.add_argument("--no_html", action="store_true", help="do not save intermediate training results to html")
        # Saving parameters
        parser.add_argument("--save_latest_freq", type=int, default=5000, help="frequency of saving the latest results")
        parser.add_argument("--save_epoch_freq", type=int, default=5, help="frequency of saving checkpoints at the end of epochs")
        parser.add_argument("--save_by_iter", action="store_true", help="whether saves model by iteration")
        parser.add_argument("--continue_train", action="store_true", help="continue training: load the latest model")
        parser.add_argument("--epoch_count", type=int, default=1, help="the starting epoch count")
        parser.add_argument("--phase", type=str, default="train", help="train, val, test, etc")
        # Training parameters
        parser.add_argument("--n_epochs", type=int, default=100, help="number of epochs with the initial learning rate")
        parser.add_argument("--n_epochs_decay", type=int, default=100, help="number of epochs to linearly decay learning rate to zero")
        parser.add_argument("--beta1", type=float, default=0.5, help="momentum term of adam")
        parser.add_argument("--lr", type=float, default=0.0002, help="initial learning rate for adam")
        parser.add_argument("--gan_mode", type=str, default="lsgan", help="the type of GAN objective [vanilla | lsgan | wgangp]")
        parser.add_argument("--pool_size", type=int, default=50, help="the size of image buffer that stores previously generated images")
        parser.add_argument("--lr_policy", type=str, default="linear", help="learning rate policy [linear | step | plateau | cosine]")
        parser.add_argument("--lr_decay_iters", type=int, default=50, help="multiply by a gamma every lr_decay_iters iterations")

        self.isTrain = True
        return parser


class TestOptions(BaseOptions):
    """Test-specific options extending BaseOptions."""

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument("--results_dir", type=str, default="./results/", help="saves results here")
        parser.add_argument("--aspect_ratio", type=float, default=1.0, help="aspect ratio of result images")
        parser.add_argument("--phase", type=str, default="test", help="train, val, test, etc")
        parser.add_argument("--eval", action="store_true", help="use eval mode during test time")
        parser.add_argument("--num_test", type=int, default=50, help="how many test images to run")
        parser.set_defaults(model="pix2pix")
        parser.set_defaults(load_size=parser.get_default("crop_size"))
        self.isTrain = False
        return parser
