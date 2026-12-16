"""Residual image translator and patch discriminator for unpaired training."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

WORK_SIZE = (320, 180)
SEED_SIZE = (640, 360)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Version 1 squashed the shortcut through tanh, so even a zero residual lowered contrast.
# Version 2 adds the residual in tanh's pre-activation space, so a zero residual keeps the shortcut.
GENERATOR_VERSION = 2


def image_files(directory):
    files = sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    if not files:
        raise ValueError(f"No images found in {directory}")
    return files


def to_frame(image):
    """Center-crop a PIL image to 16:9 and return a 3x180x320 tensor in [-1, 1]."""
    cropped = ImageOps.fit(image.convert("RGB"), WORK_SIZE, method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(cropped)).permute(2, 0, 1).float().div_(127.5).sub_(1)


def read_frame(path):
    with Image.open(path) as image:
        return to_frame(ImageOps.exif_transpose(image))


def as_image(frame):
    pixels = frame.detach().clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0)
    return Image.fromarray(pixels.contiguous().cpu().numpy())


def layer(ch_in, ch_out, stride=1):
    return nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, stride, 1, padding_mode="reflect"),
                         nn.InstanceNorm2d(ch_out, affine=True), nn.ReLU())


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(layer(width, width),
                                 nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
                                 nn.InstanceNorm2d(width, affine=True))

    def forward(self, x):
        return x + self.net(x)


class Generator(nn.Module):
    def __init__(self, version=GENERATOR_VERSION):
        super().__init__()
        if version not in (1, 2):
            raise ValueError(f"Unknown generator version {version}")
        self.version = version
        self.encoder = nn.Sequential(layer(3, 24, 2), layer(24, 64, 2))
        self.body = nn.Sequential(ResidualBlock(64), ResidualBlock(64), ResidualBlock(64))
        self.decoder = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), layer(64, 32),
                                     nn.Upsample(scale_factor=2, mode="nearest"), layer(32, 16),
                                     nn.Conv2d(16, 3, 3, padding=1))
        nn.init.normal_(self.decoder[-1].weight, std=0.005)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, frame):
        # A coarse RGB shortcut anchors large objects and broadens flat color regions.
        coarse = F.interpolate(F.avg_pool2d(frame, 2), scale_factor=2, mode="nearest")
        residual = self.decoder(self.body(self.encoder(frame)))
        if self.version == 1:
            return torch.tanh(coarse + residual)
        return torch.tanh(torch.atanh(coarse.clamp(-0.999, 0.999)) + residual)


def load_generator(checkpoint, device="cpu"):
    """Return an eval-mode generator and the checkpoint's training step."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    gen = Generator(state.get("generator_version", 1))
    gen.load_state_dict(state["generator"])
    return gen.to(device).eval(), state["step"]


class Discriminator(nn.Sequential):
    def __init__(self):
        blocks = []
        incoming = 3
        for outgoing in (32, 64, 96, 128):
            blocks.extend([nn.utils.parametrizations.spectral_norm(nn.Conv2d(incoming, outgoing, 4, 2, 1)),
                           nn.LeakyReLU(0.2)])
            incoming = outgoing
        super().__init__(*blocks, nn.Conv2d(incoming, 1, 3, padding=1))
