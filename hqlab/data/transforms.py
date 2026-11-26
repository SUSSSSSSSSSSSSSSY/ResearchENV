import torch
from torch import Tensor
from torch.nn import functional as F


def downsample(images: Tensor, k: int) -> Tensor:
    """Average pool (N, H, W) images and flatten them to (N, k*k)."""
    if not images.is_floating_point():
        images = images.to(torch.float32)
    return F.adaptive_avg_pool2d(images.unsqueeze(1), (k, k)).flatten(1)


def extract_patches(
    images: Tensor, k: int, stride: int, pad: int = 0
) -> tuple[Tensor, Tensor]:
    """Return row-major (N, P, k*k) patches and (P, 2) grid positions."""
    if pad:
        images = F.pad(images, (pad, pad, pad, pad))
    windows = images.unfold(1, k, stride).unfold(2, k, stride)
    rows, cols = windows.shape[1:3]
    row = torch.arange(rows, device=images.device).repeat_interleave(cols)
    col = torch.arange(cols, device=images.device).repeat(rows)
    positions = torch.stack((row, col), dim=1)
    return windows.reshape(images.shape[0], rows * cols, k * k), positions


def group_vectors(x: Tensor, k: int = 3) -> Tensor:
    """Group (N, D) features into zero-padded (N, ceil(D/k), k) vectors."""
    n, d = x.shape
    pad = -d % k
    if pad:
        x = torch.cat((x, x.new_zeros(n, pad)), dim=1)
    return x.reshape(n, (d + pad) // k, k)
