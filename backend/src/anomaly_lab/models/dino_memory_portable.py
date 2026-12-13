"""Portable ONNX graph for `dino_memory` (`per_image` + `global_knn`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from anomaly_lab.models.preprocessing import IMAGENET_MEAN, IMAGENET_STD


class PortableDinoMemory(nn.Module):
    """Frozen pinned ViT encoder + L2-normalized layer concat + coreset kNN + blur."""

    def __init__(
        self,
        encoder: Any,
        *,
        indices: Sequence[int],
        bank: Tensor,
        num_neighbors: int,
        grid: tuple[int, int],
        output_size: tuple[int, int],
        blur_sigma: float,
        score_percentile: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.indices = [int(i) for i in indices]
        self.num_neighbors = min(int(num_neighbors), int(bank.shape[0]))
        self.grid = grid
        self.output_size = output_size
        self.blur_sigma = float(blur_sigma)
        self.score_percentile = float(score_percentile)

        self.register_buffer(
            "pixel_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "pixel_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer("bank", bank.detach().clone().to(torch.float32))
        self.register_buffer("bank_sq", (bank.detach().clone().to(torch.float32).pow(2)).sum(dim=1))

        if self.blur_sigma > 0:
            radius = max(1, int(torch.ceil(torch.tensor(3.0 * self.blur_sigma)).item()))
            coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
            kernel = torch.exp(-(coords * coords) / (2.0 * self.blur_sigma * self.blur_sigma))
            kernel = kernel / kernel.sum()
            self.blur_radius = radius
            self.register_buffer("h_kernel", kernel.view(1, 1, 1, -1))
            self.register_buffer("v_kernel", kernel.view(1, 1, -1, 1))
        else:
            self.blur_radius = 0

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        if image.shape[1] == 1:
            image = image.expand(-1, 3, -1, -1)
        x = (image - self.get_buffer("pixel_mean")) / self.get_buffer("pixel_std")
        maps = self.encoder.forward_intermediates(
            x,
            indices=self.indices,
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        # Per-layer L2 normalization, concat along channels, re-normalize (`image_patch_features`).
        normed_layers = [functional.normalize(m, p=2.0, dim=1, eps=1e-12) for m in maps]
        concat = torch.cat(normed_layers, dim=1)
        fused = functional.normalize(concat, p=2.0, dim=1, eps=1e-12)
        patches = fused[0].flatten(1).transpose(0, 1)  # (P, D)

        bank = self.get_buffer("bank")
        bank_sq = self.get_buffer("bank_sq")
        q_sq = patches.pow(2).sum(dim=1, keepdim=True)
        dists = (q_sq + bank_sq.unsqueeze(0) - 2.0 * (patches @ bank.T)).clamp_min(0.0)
        nearest = dists.topk(k=self.num_neighbors, largest=False, dim=1).values.mean(dim=1)

        # Patch-grid percentile score matching np.percentile(..., method="linear").
        flat = nearest.reshape(-1)
        n = int(flat.numel())
        pos = (n - 1) * (self.score_percentile / 100.0)
        lo = int(pos)
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        sorted_vals, _ = torch.sort(flat)
        score = (sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac).reshape(1)

        grid_map = nearest.reshape(1, 1, self.grid[0], self.grid[1])
        upsampled = functional.interpolate(
            grid_map, size=self.output_size, mode="bilinear", align_corners=False
        )
        if self.blur_radius > 0:
            padded = functional.pad(
                upsampled, (self.blur_radius, self.blur_radius, 0, 0), mode="replicate"
            )
            blurred = functional.conv2d(padded, self.get_buffer("h_kernel"))
            padded = functional.pad(
                blurred, (0, 0, self.blur_radius, self.blur_radius), mode="replicate"
            )
            final_map = functional.conv2d(padded, self.get_buffer("v_kernel"))
        else:
            final_map = upsampled
        return final_map, score
