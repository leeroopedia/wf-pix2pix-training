"""Pix2Pix model for paired image-to-image translation.

Implements a conditional GAN that learns a mapping from input images to output
images given paired training data. Uses a U-Net generator and PatchGAN discriminator
with adversarial loss + weighted L1 reconstruction loss.

Reference: https://arxiv.org/pdf/1611.07004.pdf
"""

import torch
from .base_model import BaseModel
from . import networks


class Pix2PixModel(BaseModel):
    """Pix2pix model for learning a mapping from input to output images given paired data.

    Training requires '--dataset_mode aligned' dataset.
    Default configuration:
        - Generator: '--netG unet_256' U-Net generator
        - Discriminator: '--netD basic' PatchGAN (70x70)
        - GAN loss: '--gan_mode vanilla' (cross-entropy)
        - Training objective: GAN Loss + lambda_L1 * ||G(A)-B||_1
    """

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add pix2pix-specific options and set default values.

        Pix2pix uses batch normalization, U-Net generator, vanilla GAN loss,
        aligned datasets, and no image buffer (pool_size=0).

        Args:
            parser: Original option parser.
            is_train: Whether training or test phase.

        Returns:
            The modified parser.
        """
        parser.set_defaults(norm="batch", netG="unet_256", dataset_mode="aligned")
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode="vanilla")
            parser.add_argument(
                "--lambda_L1", type=float, default=100.0,
                help="weight for L1 loss"
            )
        return parser

    def __init__(self, opt):
        """Initialize the pix2pix model.

        Args:
            opt: Stores all experiment flags.
        """
        BaseModel.__init__(self, opt)
        self.loss_names = ["G_GAN", "G_L1", "D_real", "D_fake"]
        self.visual_names = ["real_A", "fake_B", "real_B"]
        if self.isTrain:
            self.model_names = ["G", "D"]
        else:
            self.model_names = ["G"]
        self.device = opt.device

        # Define generator
        self.netG = networks.define_G(
            opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
            not opt.no_dropout, opt.init_type, opt.init_gain
        )

        if self.isTrain:
            # Define conditional discriminator (input_nc + output_nc channels)
            self.netD = networks.define_D(
                opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain
            )
            # Define loss functions
            self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
            self.criterionL1 = torch.nn.L1Loss()
            # Initialize optimizers
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)

    def set_input(self, input):
        """Unpack input data from the dataloader and perform preprocessing.

        The 'direction' option controls which side is input vs. output (AtoB or BtoA).

        Args:
            input: Dictionary with keys 'A', 'B', 'A_paths', 'B_paths'.
        """
        AtoB = self.opt.direction == "AtoB"
        self.real_A = input["A" if AtoB else "B"].to(self.device)
        self.real_B = input["B" if AtoB else "A"].to(self.device)
        self.image_paths = input["A_paths" if AtoB else "B_paths"]

    def forward(self):
        """Run forward pass: G(A) -> fake_B."""
        self.fake_B = self.netG(self.real_A)

    def backward_D(self):
        """Calculate GAN loss for the discriminator."""
        # Fake: stop backprop to generator by detaching fake_B
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        # Real
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        # Combine and backprop
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self.loss_D.backward()

    def backward_G(self):
        """Calculate GAN and L1 loss for the generator."""
        # Adversarial loss: G(A) should fool D
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        # Reconstruction loss: G(A) should be close to B
        self.loss_G_L1 = self.criterionL1(self.fake_B, self.real_B) * self.opt.lambda_L1
        # Combine and backprop
        self.loss_G = self.loss_G_GAN + self.loss_G_L1
        self.loss_G.backward()

    def optimize_parameters(self):
        """Run forward pass, then update D and G networks."""
        self.forward()
        # Update D
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()
        # Update G
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
