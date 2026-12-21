"""Enhance a single low-light image or a flat directory with UG-Prior."""

import argparse
from pathlib import Path

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def image_pairs(source, output):
    if not source.exists():
        raise ValueError(f"Input does not exist: {source}")
    if output.exists() and not output.is_dir():
        raise ValueError("--output must be a directory.")
    parent = source if source.is_dir() else source.parent
    if parent.resolve() == output.resolve():
        raise ValueError("Use a separate output directory.")
    files = [source] if source.is_file() else sorted(source.iterdir())
    pairs = [
        (p, output / (p.stem + ".png"))
        for p in files
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]
    if not pairs:
        raise ValueError(f"No supported images in {source}")
    if len({dest.name.casefold() for _, dest in pairs}) != len(pairs):
        raise ValueError("Multiple inputs would produce the same PNG. Use unique file stems.")
    for _, dest in pairs:
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Output already exists: {dest}. Choose a fresh directory.")
    return pairs


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--input", required=True, type=Path, help="Image file or directory")
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for enhanced PNGs"
    )
    parser.add_argument(
        "--flux-path", required=True, type=Path, help="Local FLUX.1-dev Diffusers directory"
    )
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="UG-Prior checkpoint directory"
    )
    parser.add_argument("--resolution", type=int, default=1024, help="Square processing size")
    parser.add_argument("--steps", type=int, default=28, help="Euler steps")
    parser.add_argument("--seed", type=int, default=42, help="Initial noise seed")
    parser.add_argument(
        "--prior-refine",
        type=float,
        default=0.2,
        help="Update strength (zero disables refinement)",
    )
    parser.add_argument(
        "--prior-refine-start-ratio",
        type=float,
        default=0.25,
        help="Fraction before the first update",
    )
    args = parser.parse_args()
    try:
        pairs = image_pairs(args.input, args.output)
    except ValueError as error:
        parser.error(str(error))
    if not (args.flux_path / "model_index.json").is_file():
        parser.error("Missing model_index.json. Provide a local Diffusers directory.")
    for name in ("default.safetensors", "iim.pth", "prior_proj_out.pth"):
        if not (args.checkpoint / name).is_file():
            parser.error(f"Missing checkpoint file: {args.checkpoint / name}")

    from PIL import Image
    from ugprior.pipeline import UGPriorPipeline

    pipeline = UGPriorPipeline(
        args.flux_path.resolve(),
        args.checkpoint.resolve(),
        resolution=args.resolution,
        steps=args.steps,
        seed=args.seed,
        strength=args.prior_refine,
        start_ratio=args.prior_refine_start_ratio,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for index, (source, dest) in enumerate(pairs, 1):
        print(f"[{index}/{len(pairs)}] {source.name} -> {dest}", flush=True)
        with Image.open(source) as image:
            result = pipeline(image)
        with dest.open("xb") as stream:
            result.save(stream, format="PNG")


if __name__ == "__main__":
    main()
