"""UG-Prior six-channel conditioning (Section 3.2).
Gaussian color responses adapted from CIConv, https://github.com/Attila94/CIConv.
"""

import math
import torch
import torch.nn.functional as F
from torch import nn

# Preserve the numerical constants used with the released checkpoint.
EPS = 1e-4


def gaussian_basis(log_scale):
    """Normalized Gaussian and its two spatial derivatives."""
    std = torch.pow(2, log_scale).clamp_min(0.4)
    radius = torch.ceil(3 * std + 0.5).item()
    axis = torch.arange(-radius, radius + 1, device=std.device)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    gx = torch.exp(-((x / std) ** 2) / 2)
    gy = torch.exp(-((y / std) ** 2) / 2)
    g = gx * gy
    dx = -x / (std**3 * 2 * math.pi) * gx * gy
    dy = -y / (std**3 * 2 * math.pi) * gy * gx
    return torch.stack(
        [
            g / (g.sum() + EPS),
            dx / (dx.abs() + EPS).sum(),
            dy / (dy.abs() + EPS).sum(),
        ]
    )[:, None]


def _validate_positive_odd(value, name):
    value = int(value)
    if value <= 0 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer, got {value}.")
    return value


def _shifted_reflect_views(image, window_size):
    """Yield spatial offsets and reflected neighbor views without unfolding.

    Keeping one shifted view at a time avoids materializing
    ``[B, C, K*K, H, W]``, which is prohibitively large for 1024 x 1024 inputs.
    """
    radius = window_size // 2
    height, width = image.shape[-2:]
    if radius == 0:
        yield 0, 0, image
        return
    if height <= radius or width <= radius:
        raise ValueError(
            f"Denoise window {window_size} is too large for input " f"{height}x{width}."
        )
    padded = F.pad(
        image,
        (radius, radius, radius, radius),
        mode="reflect",
    )
    for offset_y in range(-radius, radius + 1):
        start_y = radius + offset_y
        for offset_x in range(-radius, radius + 1):
            start_x = radius + offset_x
            yield (
                offset_y,
                offset_x,
                padded[
                    :,
                    :,
                    start_y : start_y + height,
                    start_x : start_x + width,
                ],
            )


def bilateral_denoise_tensor(
    image,
    kernel_size=5,
    sigma_color=0.08,
    sigma_space=2.0,
    eps=1e-8,
):
    """Edge-preserving bilateral filtering for BCHW tensors in [0, 1]."""
    if image.ndim != 4:
        raise ValueError(f"Expected BCHW image, got {tuple(image.shape)}.")
    kernel_size = _validate_positive_odd(kernel_size, "kernel_size")
    sigma_color = float(sigma_color)
    sigma_space = float(sigma_space)
    if sigma_color <= 0 or not math.isfinite(sigma_color):
        raise ValueError(f"sigma_color must be finite and positive, got {sigma_color}.")
    if sigma_space <= 0 or not math.isfinite(sigma_space):
        raise ValueError(f"sigma_space must be finite and positive, got {sigma_space}.")

    center = image.float()
    weighted_sum = torch.zeros_like(center)
    weight_sum = torch.zeros_like(center[:, :1])
    color_denominator = 2.0 * sigma_color**2
    spatial_denominator = 2.0 * sigma_space**2
    for offset_y, offset_x, neighbor in _shifted_reflect_views(
        center,
        kernel_size,
    ):
        color_distance = (neighbor - center).square().mean(dim=1, keepdim=True)
        spatial_distance = float(offset_y**2 + offset_x**2)
        weight = torch.exp(
            -color_distance / color_denominator - spatial_distance / spatial_denominator
        )
        weighted_sum = weighted_sum + neighbor * weight
        weight_sum = weight_sum + weight
    return (weighted_sum / weight_sum.clamp_min(eps)).to(dtype=image.dtype)


_CONFIDENCE_WINDOW = 7
_SCHARR_ENERGY = 236.0 / 1024.0


def _confidence_average(value):
    pad = _CONFIDENCE_WINDOW // 2
    return F.avg_pool2d(
        F.pad(value, (pad, pad, pad, pad), mode="reflect"),
        kernel_size=_CONFIDENCE_WINDOW,
        stride=1,
    )


def spatial_confidence(image_rgb):
    """Return the spatial confidence q for a floating ``[B,3,H,W]`` RGB tensor."""
    if image_rgb.ndim != 4 or image_rgb.shape[1] != 3:
        raise ValueError(
            "confidence input must be [B,3,H,W], got " f"{tuple(image_rgb.shape)}."
        )
    if image_rgb.shape[-2] <= 3 or image_rgb.shape[-1] <= 3:
        raise ValueError("spatial_confidence requires spatial dimensions larger than 3.")
    rgb = image_rgb.float()
    luminance = 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]
    mean = _confidence_average(luminance)
    scharr_x = (
        luminance.new_tensor(((3.0, 0.0, -3.0), (10.0, 0.0, -10.0), (3.0, 0.0, -3.0))).view(
            1, 1, 3, 3
        )
        / 32.0
    )
    scharr_y = scharr_x.transpose(-1, -2).contiguous()
    padded = F.pad(luminance, (1, 1, 1, 1), mode="reflect")
    grad_x = F.conv2d(padded, scharr_x)
    grad_y = F.conv2d(padded, scharr_y)
    tensor_xx = _confidence_average(grad_x.square())
    tensor_xy = _confidence_average(grad_x * grad_y)
    tensor_yy = _confidence_average(grad_y.square())
    trace = tensor_xx + tensor_yy
    discriminant = torch.sqrt(
        ((tensor_xx - tensor_yy).square() + 4.0 * tensor_xy.square()).clamp_min(0.0)
    )
    lambda_1 = (0.5 * (trace + discriminant)).clamp_min(0.0)
    lambda_2 = (0.5 * (trace - discriminant)).clamp_min(0.0)
    lambda_1 = lambda_1 / _SCHARR_ENERGY
    lambda_2 = lambda_2 / _SCHARR_ENERGY
    dc_energy = mean.square()
    coherent_energy = (lambda_1 - lambda_2).clamp_min(0.0)
    isotropic_energy = 2.0 * lambda_2
    numerator = dc_energy + coherent_energy
    denominator = numerator + isotropic_energy
    safe_denominator = torch.where(
        denominator == 0.0, torch.ones_like(denominator), denominator
    )
    return torch.where(
        denominator == 0.0,
        torch.zeros_like(denominator),
        numerator / safe_denominator,
    ).clamp(0.0, 1.0)


def color_prior(rgb):
    """Reliability-weighted circular hue and saturation (Eq. 5)."""
    filtered = bilateral_denoise_tensor(rgb)
    r, g, b = filtered.chunk(3, dim=1)
    value, index = filtered.max(dim=1, keepdim=True)
    delta = value - filtered.min(dim=1, keepdim=True).values
    saturation = torch.where(value > 0.008, delta / value.clamp_min(0.008), 0.0)
    safe = delta.clamp_min(0.008)
    hue = torch.where(
        index == 0,
        ((g - b) / safe) % 6.0,
        torch.where(index == 1, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    angle = torch.where(delta > 1e-4, hue, 0.0) / 6.0 * 2 * math.pi
    energy = (0.2126 * r + 0.7152 * g + 0.0722 * b).square()
    reliability = energy / (energy + 0.03**2)
    return torch.cat([angle.sin(), angle.cos(), saturation], dim=1) * reliability


def router(inputs, outputs, *, global_pool=False):
    layers = [
        nn.Conv2d(inputs, 16, 3, padding=1, padding_mode="reflect"),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1, padding_mode="reflect"),
        nn.SiLU(),
    ]
    if global_pool:
        layers.append(nn.AdaptiveAvgPool2d(1))
    return nn.Sequential(*layers, nn.Conv2d(16, outputs, 1))


class AdaptiveMultiScalePrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("learned_scales", torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5]).log2())
        self.register_buffer("scale_coordinates", torch.linspace(0.0, 1.0, 5))
        self.register_buffer(
            "gcm", torch.tensor([[0.06, 0.63, 0.27], [0.3, 0.04, -0.35], [0.34, -0.6, 0.17]])
        )
        self.weight_net = router(3, 5)
        self.curve_param_net = router(4, 2, global_pool=True)

    def scale_weights(self, rgb):
        q = spatial_confidence(rgb)
        raw = self.curve_param_net(torch.cat([rgb, q], dim=1))
        beta = raw[:, :1].sigmoid()
        gamma = raw[:, 1:].exp()
        coordinates = self.scale_coordinates.view(1, -1, 1, 1)
        curve = beta + (1.0 - beta) * coordinates.pow(gamma)
        gain = q + (1.0 - q) * curve
        return F.softmax(self.weight_net(rgb) + gain.log(), dim=1)

    def forward(self, rgb):
        rgb = rgb.float()
        weights = self.scale_weights(rgb)
        signals = (self.gcm @ rgb.flatten(2)).view_as(rgb).chunk(3, dim=1)
        hue, saturation, structure = 0, 0, 0
        for scale, weight in zip(self.learned_scales.split(1), weights.split(1, dim=1)):
            kernel = gaussian_basis(scale)
            pad = kernel.shape[-1] // 2
            energy, first, second = [
                F.conv2d(F.pad(signal, (pad,) * 4, mode="reflect"), kernel)
                for signal in signals
            ]
            e, ex, ey = energy.chunk(3, dim=1)
            el, ell = first[:, :1], second[:, :1]
            hue += torch.atan2(ell, el + EPS) * weight
            saturation += (el**2 + ell**2) / (e**2 + EPS) * weight
            denom = e + EPS
            denom = torch.where(denom >= 0, 1.0, -1.0) * denom.abs().clamp_min(1e-6)
            structure += torch.atan((ex / denom) ** 2 + (ey / denom) ** 2) * weight

        log_sat = torch.log(saturation.clamp_min(1e-6) + EPS)
        features = torch.cat([hue, log_sat, structure], dim=1)
        mean = features.mean(dim=(2, 3), keepdim=True)
        variance = features.var(dim=(2, 3), keepdim=True, unbiased=False)
        normalized = (features - mean) / torch.sqrt(variance + 1e-5)
        return torch.cat([normalized, color_prior(rgb)], dim=1)


def prior_encoder():
    return nn.Sequential(
        nn.Conv2d(6, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(32, 16, 3, 1, 1),
    )
