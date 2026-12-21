"""Residual prior decoder and FLUX token layout conversions (Appendix D.1)."""

from typing import Tuple
import torch
from torch import nn
import torch.nn.functional as F

GridShape = Tuple[int, int]


def _validate_grid_shape(grid_shape: GridShape, token_count: int) -> GridShape:
    if len(grid_shape) != 2:
        raise ValueError(f"grid_shape must be (height, width), got {grid_shape}.")
    height, width = (int(grid_shape[0]), int(grid_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError(f"grid_shape values must be positive, got {(height, width)}.")
    if height * width != token_count:
        raise ValueError(
            "Token grid size mismatch: "
            f"height={height}, width={width}, token_count={token_count}."
        )
    return height, width


def tokens_to_spatial_map(
    tokens: torch.Tensor,
    grid_shape: GridShape,
) -> torch.Tensor:
    if tokens.ndim != 3:
        raise ValueError(f"Expected [B, N, C] tokens, got shape={tuple(tokens.shape)}.")
    batch_size, token_count, channels = tokens.shape
    height, width = _validate_grid_shape(grid_shape, token_count)
    return tokens.transpose(1, 2).contiguous().view(batch_size, channels, height, width)


def spatial_map_to_tokens(feature_map: torch.Tensor) -> torch.Tensor:
    if feature_map.ndim != 4:
        raise ValueError(
            f"Expected [B, C, H, W] feature map, got shape={tuple(feature_map.shape)}."
        )
    return feature_map.flatten(2).transpose(1, 2).contiguous()


def unpack_flux_tokens(
    tokens: torch.Tensor,
    grid_shape: GridShape,
) -> torch.Tensor:
    """Undo FLUX's 2x2 latent packing: [B, HW, 4C] -> [B, C, 2H, 2W]."""
    if tokens.ndim != 3:
        raise ValueError(f"Expected [B, N, C] tokens, got shape={tuple(tokens.shape)}.")
    batch_size, token_count, packed_channels = tokens.shape
    height, width = _validate_grid_shape(grid_shape, token_count)
    if packed_channels % 4 != 0:
        raise ValueError(
            "FLUX packed token channels must be divisible by 4, "
            f"got channels={packed_channels}."
        )

    latent_channels = packed_channels // 4
    latent = tokens.view(
        batch_size,
        height,
        width,
        latent_channels,
        2,
        2,
    )
    latent = latent.permute(0, 3, 1, 4, 2, 5)
    return latent.reshape(batch_size, latent_channels, height * 2, width * 2)


def pack_flux_latents(latents: torch.Tensor) -> torch.Tensor:
    """Apply FLUX's 2x2 latent packing: [B, C, 2H, 2W] -> [B, HW, 4C]."""
    if latents.ndim != 4:
        raise ValueError(f"Expected [B, C, H, W] latent map, got shape={tuple(latents.shape)}.")
    batch_size, channels, height, width = latents.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            "FLUX latent-map height and width must both be even, got "
            f"shape={tuple(latents.shape)}."
        )

    packed = latents.view(
        batch_size,
        channels,
        height // 2,
        2,
        width // 2,
        2,
    )
    packed = packed.permute(0, 2, 4, 1, 3, 5)
    return packed.reshape(
        batch_size,
        (height // 2) * (width // 2),
        channels * 4,
    )


class _ChannelLayerNorm2d(nn.Module):
    """Apply LayerNorm over channels independently at every spatial position."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        weight = self.weight.view(1, -1, 1, 1)
        bias = self.bias.view(1, -1, 1, 1)
        return normalized * weight + bias


class _ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = _ChannelLayerNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.norm2 = _ChannelLayerNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return residual + x


class _AntialiasedDownsample(nn.Module):
    """Halve spatial dimensions with antialiasing, then project channels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_size = (
            (x.shape[-2] + 1) // 2,
            (x.shape[-1] + 1) // 2,
        )
        x = F.interpolate(
            x,
            size=target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return self.proj(x)


class _ResizeConvUpsample(nn.Module):
    """Resize to the skip resolution, then project with a standard convolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor, target_size: GridShape) -> torch.Tensor:
        x = F.interpolate(
            x,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        return self.proj(x)


class PriorUNetResidualDecoder(nn.Module):
    """Decode a residual on the packed grid, then refine after unpacking."""

    def __init__(self):
        super().__init__()
        self.hidden_dim = 3072
        self.token_dim = 64
        self.in_proj = nn.Conv2d(3072, 96, 1)
        self.enc1 = _ResidualConvBlock(96, 96)
        self.down1 = _AntialiasedDownsample(96, 192)
        self.enc2 = _ResidualConvBlock(192, 192)
        self.down2 = _AntialiasedDownsample(192, 384)
        self.enc3 = _ResidualConvBlock(384, 384)
        self.down3 = _AntialiasedDownsample(384, 384)
        self.enc4 = _ResidualConvBlock(384, 384)
        self.down4 = _AntialiasedDownsample(384, 384)
        self.bottleneck = _ResidualConvBlock(384, 384)
        self.up1 = _ResizeConvUpsample(384, 384)
        self.dec1 = _ResidualConvBlock(768, 384)
        self.up2 = _ResizeConvUpsample(384, 384)
        self.dec2 = _ResidualConvBlock(768, 384)
        self.up3 = _ResizeConvUpsample(384, 192)
        self.dec3 = _ResidualConvBlock(384, 192)
        self.up4 = _ResizeConvUpsample(192, 96)
        self.dec4 = _ResidualConvBlock(192, 96)
        self.out_proj = nn.Conv2d(96, 64, 3, padding=1)
        self.latent_refine_in = nn.Conv2d(32, 64, 3, padding=1)
        self.latent_refine_body = nn.Sequential(
            _ResidualConvBlock(64, 64), _ResidualConvBlock(64, 64)
        )
        self.latent_refine_out = nn.Conv2d(64, 16, 3, padding=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        base_tokens: torch.Tensor,
        grid_shape: GridShape,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3 or base_tokens.ndim != 3:
            raise ValueError(
                "Prior decoder expects [B, N, C] tensors, got "
                f"hidden={tuple(hidden_states.shape)}, base={tuple(base_tokens.shape)}."
            )
        if hidden_states.shape[:2] != base_tokens.shape[:2]:
            raise ValueError(
                "Prior decoder hidden/base batch or token mismatch: "
                f"hidden={tuple(hidden_states.shape)}, base={tuple(base_tokens.shape)}."
            )
        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, got {hidden_states.shape[-1]}."
            )
        if base_tokens.shape[-1] != self.token_dim:
            raise ValueError(
                f"Expected token_dim={self.token_dim}, got {base_tokens.shape[-1]}."
            )

        hidden_map = tokens_to_spatial_map(hidden_states, grid_shape)
        base_latents = unpack_flux_tokens(base_tokens, grid_shape)

        x1 = self.enc1(self.in_proj(hidden_map))
        x2 = self.enc2(self.down1(x1))
        x3 = self.enc3(self.down2(x2))
        x4 = self.enc4(self.down3(x3))
        x5 = self.bottleneck(self.down4(x4))

        y = self.dec1(torch.cat([self.up1(x5, x4.shape[-2:]), x4], dim=1))
        y = self.dec2(torch.cat([self.up2(y, x3.shape[-2:]), x3], dim=1))
        y = self.dec3(torch.cat([self.up3(y, x2.shape[-2:]), x2], dim=1))
        y = self.dec4(torch.cat([self.up4(y, x1.shape[-2:]), x1], dim=1))

        residual_tokens = spatial_map_to_tokens(self.out_proj(y))
        residual_latents = unpack_flux_tokens(
            residual_tokens,
            grid_shape,
        ).to(dtype=base_latents.dtype)

        decoded_latents = base_latents + residual_latents
        refine_input = torch.cat([base_latents, residual_latents], dim=1)
        features = self.latent_refine_body(self.latent_refine_in(refine_input))
        return decoded_latents + self.latent_refine_out(features)
