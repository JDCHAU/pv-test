"""Configurable, model-independent preprocessing for thermal crops.

Preprocessing has two stages:

1. ``to_uint8(image, config)``: deterministic geometry and colour encoding. Returns a
   ``uint8`` array ``[C, size, size]``. This output can be cached.
2. ``to_float(batch, config)``: scale to ``0..1`` and normalize with the configured
   mean and standard deviation. Works on a single image or a batch, on any device.

``augment(batch, config)`` is applied between the two stages, on ``0..1`` values, so
that padding stays black. Augmentation is for training data only.

Colour encodings (``colour``):

* ``rgb``: PVF false-colour pixels as stored in the TIFF. ISM crops are single-channel
  and are replicated to three identical channels.
* ``gray``: one luminance channel. PVF is converted with PIL ``convert("L")``
  (ITU-R 601-2: ``0.299 R + 0.587 G + 0.114 B``). ISM is unchanged.
* ``gray3``: ``gray`` replicated to three channels, for backbones that expect RGB.

Geometry (``resize``):

* ``fit_height``: scale to ``size`` px height, keep the aspect ratio and centre on a
  black square canvas. With ``portrait=True`` landscape crops are first rotated by 90°,
  so the width never exceeds the height.
* ``fit_longest``: scale the longer side to ``size`` and centre-pad both axes.
* ``stretch``: resize to ``size x size`` without keeping the aspect ratio.
* ``native``: no upscaling. Crops larger than ``native_canvas`` are downscaled to fit,
  centre-padded on a ``native_canvas`` square, and that canvas is enlarged to ``size``
  with nearest-neighbour interpolation, so no interpolated detail is added.

``source_resolution=(w, h)`` downsamples every crop to that size before the geometry
step, e.g. ``(24, 40)`` to match PVF crops to the native ISM resolution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

COLOURS = ("rgb", "gray", "gray3")
RESIZES = ("fit_height", "fit_longest", "stretch", "native")
INTERPOLATION = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ISM_RESOLUTION = (24, 40)


@dataclass(frozen=True)
class PreprocessConfig:
    """Image geometry, colour encoding and normalization.

    ``mean``/``std`` give one value per output channel. ``None`` selects the ImageNet
    statistics (their channel average for ``gray``). ``normalize=False`` keeps ``0..1``.
    """

    size: int = 224
    colour: str = "rgb"
    resize: str = "fit_height"
    portrait: bool = True
    interpolation: str = "bicubic"
    source_resolution: tuple[int, int] | None = None
    native_canvas: int = 128
    normalize: bool = True
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        assert self.colour in COLOURS, f"colour must be one of {COLOURS}"
        assert self.resize in RESIZES, f"resize must be one of {RESIZES}"
        assert self.interpolation in INTERPOLATION, self.interpolation
        assert self.size > 0 and self.native_canvas > 0
        for name in ("mean", "std", "source_resolution"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))
        if self.mean is not None or self.std is not None:
            assert self.mean is not None and self.std is not None, "set mean and std"
            assert len(self.mean) == len(self.std) == self.channels, (
                f"mean/std need {self.channels} values for colour={self.colour!r}"
            )

    @property
    def channels(self) -> int:
        return 1 if self.colour == "gray" else 3

    def stats(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Normalization mean and std, one value per output channel."""
        if self.mean is not None:
            return self.mean, self.std
        if self.channels == 1:
            return (float(np.mean(IMAGENET_MEAN)),), (float(np.mean(IMAGENET_STD)),)
        return IMAGENET_MEAN, IMAGENET_STD

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "PreprocessConfig":
        return cls(**values)


@dataclass(frozen=True)
class AugmentConfig:
    """Random training augmentation. Each sample draws its own parameters.

    Flips and the 180° rotation are applied with the given probabilities. ``translate``
    is the maximum shift as a fraction of the image side, ``scale``, ``brightness``
    and ``contrast`` are multiplicative ranges. Every channel receives the same
    transform, so a grayscale input stays grayscale.
    """

    hflip: float = 0.5
    vflip: float = 0.5
    rot180: float = 0.5
    translate: float = 0.1
    scale: tuple[float, float] = (0.9, 1.1)
    brightness: tuple[float, float] = (0.9, 1.1)
    contrast: tuple[float, float] = (0.9, 1.1)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, PreprocessConfig] = {
    "default": PreprocessConfig(),
    "gray": PreprocessConfig(colour="gray"),
    "gray3": PreprocessConfig(colour="gray3"),
    "ism_resolution": PreprocessConfig(source_resolution=ISM_RESOLUTION),
    "native128": PreprocessConfig(resize="native"),
}
NO_AUGMENT = AugmentConfig(
    hflip=0, vflip=0, rot180=0, translate=0, scale=(1, 1), brightness=(1, 1),
    contrast=(1, 1),
)  # fmt: skip


def preset(name: str, **overrides) -> PreprocessConfig:
    """A named configuration, optionally with changed fields."""
    return replace(PRESETS[name], **overrides)


def _encode(image: Image.Image, colour: str) -> Image.Image:
    return image.convert("RGB") if colour == "rgb" else image.convert("L")


def _fit(image: Image.Image, size: int, mode: str, resample: int) -> Image.Image:
    w, h = image.size
    if mode == "stretch":
        return image.resize((size, size), resample)
    if mode == "fit_height":
        nw, nh = min(size, max(1, round(w * size / h))), size
    else:
        scale = size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = Image.new(image.mode, (size, size), 0)
    canvas.paste(image.resize((nw, nh), resample), ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _native(image: Image.Image, cfg: PreprocessConfig, resample: int) -> Image.Image:
    c = cfg.native_canvas
    w, h = image.size
    if max(w, h) > c:
        s = c / max(w, h)
        image = image.resize((max(1, round(w * s)), max(1, round(h * s))), resample)
        w, h = image.size
    canvas = Image.new(image.mode, (c, c), 0)
    canvas.paste(image, ((c - w) // 2, (c - h) // 2))
    if c == cfg.size:
        return canvas
    return canvas.resize((cfg.size, cfg.size), Image.Resampling.NEAREST)


def to_uint8(image: Image.Image, cfg: PreprocessConfig) -> np.ndarray:
    """Decoded PIL image -> ``uint8`` array ``[C, size, size]``. Deterministic."""
    resample = INTERPOLATION[cfg.interpolation]
    image = _encode(image, cfg.colour)
    if cfg.portrait and image.width > image.height:
        image = image.transpose(Image.Transpose.ROTATE_90)
    if cfg.source_resolution is not None:
        image = image.resize(cfg.source_resolution, resample)
    if cfg.resize == "native":
        image = _native(image, cfg, resample)
    else:
        image = _fit(image, cfg.size, cfg.resize, resample)
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim == 2:
        array = array[None]
        if cfg.colour == "gray3":
            array = np.repeat(array, 3, axis=0)
    else:
        array = array.transpose(2, 0, 1)
    return np.ascontiguousarray(array)


def load_image(path, cfg: PreprocessConfig) -> np.ndarray:
    """Open an image file and apply ``to_uint8``."""
    with Image.open(path) as image:
        image.load()
        return to_uint8(image, cfg)


def to_float(x: torch.Tensor, cfg: PreprocessConfig) -> torch.Tensor:
    """``uint8`` (0..255) or float (0..1) -> normalized ``float32``. Any leading shape."""
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
    if not cfg.normalize:
        return x
    mean, std = cfg.stats()
    shape = (-1, 1, 1)
    m = torch.as_tensor(mean, dtype=torch.float32, device=x.device).view(shape)
    s = torch.as_tensor(std, dtype=torch.float32, device=x.device).view(shape)
    return (x - m) / s


def augment(
    batch: torch.Tensor,
    cfg: AugmentConfig = AugmentConfig(),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Augment ``[B, C, H, W]`` or ``[C, H, W]`` images. Returns ``float32`` in ``0..1``.

    Random numbers come from ``generator`` (CPU) when given, so results are
    reproducible on every device. Call before ``to_float``.
    """
    single = batch.dim() == 3
    x = batch[None] if single else batch
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
    n, dev = x.shape[0], x.device

    def uniform(lo: float, hi: float) -> torch.Tensor:
        return (torch.rand(n, generator=generator) * (hi - lo) + lo).to(dev)

    def sign(p: float) -> torch.Tensor:
        return (1 - 2 * (torch.rand(n, generator=generator) < p).float()).to(dev)

    sx, sy, r180 = sign(cfg.hflip), sign(cfg.vflip), sign(cfg.rot180)
    sx, sy = sx * r180, sy * r180
    scale = uniform(*cfg.scale)
    t = cfg.translate * 2  # affine_grid coordinates span 2 units per side
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0] = sx / scale
    theta[:, 1, 1] = sy / scale
    theta[:, 0, 2] = uniform(-t, t)
    theta[:, 1, 2] = uniform(-t, t)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    b = uniform(*cfg.brightness).view(n, 1, 1, 1)
    c = uniform(*cfg.contrast).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (((x - mean) * c + mean) * b).clamp_(0, 1)
    return x[0] if single else x


__all__ = [
    "AugmentConfig",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "NO_AUGMENT",
    "PRESETS",
    "PreprocessConfig",
    "augment",
    "load_image",
    "preset",
    "to_float",
    "to_uint8",
]
