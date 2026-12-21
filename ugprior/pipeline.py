"""Single-image UG-Prior inference with an immutable observation anchor."""

from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from PIL import Image

from .decoder import PriorUNetResidualDecoder, pack_flux_latents
from .prior import AdaptiveMultiScalePrior, prior_encoder
from .transformer import predict


def load_prior_modules(checkpoint):
    """Read the three FP32 components on CPU, checking every state key."""
    prior = AdaptiveMultiScalePrior()
    encoder = prior_encoder()
    decoder = PriorUNetResidualDecoder()
    weights = torch.load(checkpoint / "iim.pth", map_location="cpu", weights_only=True)
    prior.load_state_dict(weights["iim"])
    encoder.load_state_dict(weights["iim_conv"])
    head = torch.load(checkpoint / "prior_proj_out.pth", map_location="cpu", weights_only=True)
    if (
        head["decoder_type"] != type(decoder).__name__
        or head["config"]["architecture_version"] != 3
    ):
        raise ValueError("Expected a UG-Prior v3 residual decoder checkpoint.")
    decoder.load_state_dict(head["state_dict"])
    return prior, encoder, decoder


def initial_noise(resolution, seed, device):
    """Use the same packed BF16 noise for every image in a run."""
    if (resolution, seed) == (1024, 42):
        path = Path(__file__).with_name("noise.safetensors")
        from safetensors.torch import load_file

        noise = load_file(str(path))["noise_tokens"]
        if (
            noise.shape != (1, 4096, 64)
            or noise.dtype != torch.bfloat16
            or not torch.isfinite(noise).all()
        ):
            raise ValueError("Invalid bundled initial noise.")
        return noise.to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(
        (1, 16, resolution // 8, resolution // 8),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    return pack_flux_latents(noise)


class UGPriorPipeline:
    """Load once and call sequentially on RGB images."""

    @torch.no_grad()
    def __init__(
        self,
        flux_path,
        checkpoint,
        *,
        resolution=1024,
        steps=28,
        seed=42,
        strength=0.2,
        start_ratio=0.25
    ):
        if resolution < 64 or resolution % 16 or steps < 1:
            raise ValueError(
                "Resolution must be a multiple of 16 >= 64 and steps must be positive."
            )
        if not 0 <= strength <= 1 or not 0 <= start_ratio <= 1:
            raise ValueError("Strength and start ratio must be in [0, 1].")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA GPU with BF16 support is required.")
        self.device = torch.device("cuda")
        self.resolution = resolution
        self.steps = steps
        self.strength = strength
        self.start_step = int(steps * start_ratio)
        self.noise = initial_noise(resolution, seed, self.device)
        checkpoint = Path(checkpoint)
        self.prior, self.encoder, self.decoder = load_prior_modules(checkpoint)
        for module in (self.prior, self.encoder, self.decoder):
            module.eval().requires_grad_(False).to(self.device)

        pipe = FluxPipeline.from_pretrained(
            str(flux_path),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        )
        if not pipe.transformer.config.guidance_embeds:
            raise ValueError("Expected the FLUX.1-dev backbone.")
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(
            use_dynamic_shifting=True,
            base_image_seq_len=256,
            max_image_seq_len=4096,
            base_shift=0.5,
            max_shift=1.15,
            shift=3.0,
        )
        # Cache the constant empty prompt before moving the transformer to CUDA.
        for model in (pipe.text_encoder, pipe.text_encoder_2):
            model.eval().to(self.device)
        self.text, self.pooled, self.text_ids = pipe.encode_prompt(
            prompt="",
            prompt_2=None,
            device=self.device,
            max_sequence_length=512,
        )
        pipe.text_encoder = pipe.text_encoder_2 = None
        del model
        pipe.transformer.to(self.device)
        pipe.vae.eval().to(self.device)
        pipe.load_lora_weights(
            str(checkpoint),
            weight_name="default.safetensors",
            local_files_only=True,
            adapter_name="default",
        )
        pipe.set_adapters(["default"])
        pipe.transformer.eval().requires_grad_(False)
        self.pipe = pipe

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> Image.Image:
        size = self.resolution
        square = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        array = (np.asarray(square) / 255.0).transpose(2, 0, 1)
        rgb = torch.from_numpy(array).unsqueeze(0).float().to(self.device)
        features = self.encoder(self.prior(rgb)).to(torch.bfloat16)
        anchor = pack_flux_latents(features)
        current = anchor
        grid = (size // 16, size // 16)

        pipe = self.pipe
        latents, ids = pipe.prepare_latents(
            1, 16, size, size, self.text.dtype, self.device, None, self.noise.clone()
        )
        if latents.shape != anchor.shape or ids.shape[0] != anchor.shape[1]:
            raise RuntimeError("Incompatible FLUX token grid. Check the Diffusers version.")
        positions = [pipe.transformer.pos_embed(x) for x in (self.text_ids, ids, ids)]
        scheduler = pipe.scheduler
        config = scheduler.config
        mu = calculate_shift(
            latents.shape[1],
            config.base_image_seq_len,
            config.max_image_seq_len,
            config.base_shift,
            config.max_shift,
        )
        sigmas = np.linspace(1.0, 1 / self.steps, self.steps)
        scheduler.set_timesteps(sigmas=sigmas, mu=mu, device=self.device)

        for index, t in enumerate(pipe.progress_bar(scheduler.timesteps)):
            # The final proposal has no subsequent step in which to act.
            refine = self.strength > 0 and self.start_step <= index < self.steps - 1
            velocity, hidden = predict(
                pipe.transformer, latents, current, self.text, self.pooled, positions, t, refine
            )
            if refine:
                # Eqs. 10-12: decode against p(k), but blend against p(0).
                proposal = self.decoder(hidden.float(), current.float(), grid)
                current = torch.lerp(
                    anchor, pack_flux_latents(proposal).to(anchor), self.strength
                )
            latents = scheduler.step(velocity, t, latents)[0]

        z = pipe._unpack_latents(latents, size, size, pipe.vae_scale_factor)
        z = z / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        decoded = pipe.vae.decode(z, return_dict=False)[0]
        result = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
        return result.resize(image.size, Image.Resampling.BICUBIC)
