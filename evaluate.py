"""Run paired low-light enhancement benchmarks with the reference sampling settings."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

from infer import EXTENSIONS

COUNTS = {"LOL": 115, "LSRW": 50, "FiveK": 500}
FIVEK_FACTOR = 0.25


def image_index(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing image directory: {directory}")
    images = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.stem.casefold()
            if key in images:
                raise ValueError(f"Ambiguous image stems: {images[key]} and {path}")
            images[key] = path
    return images


def collect_pairs(root, dataset, limit=None):
    low = image_index(root / dataset / "low")
    high = image_index(root / dataset / "high")
    pairs = []
    for key, source in low.items():
        if dataset == "LOL" and key.startswith("low") and key[3:].isdigit():
            key = "normal" + key[3:]
        if key not in high:
            raise ValueError(f"No matching reference for {source}")
        pairs.append((source, high.pop(key)))
    if high:
        raise ValueError(f"Unmatched reference: {next(iter(high.values()))}")
    if limit is None and len(pairs) != COUNTS[dataset]:
        raise ValueError(f"{dataset}: expected {COUNTS[dataset]} pairs, found {len(pairs)}")
    if not pairs:
        raise ValueError(f"No pairs found for {dataset}")
    return pairs[:limit]


def prepare_input(image, dataset):
    rgb = image.convert("RGB")
    if dataset == "FiveK":
        pixels = np.asarray(rgb, dtype=np.float32)
        rgb = Image.fromarray(np.rint(pixels * FIVEK_FACTOR).astype(np.uint8))
    return rgb


def create_metrics():
    import pyiqa

    return {
        "psnr_rgb": pyiqa.create_metric("psnr", device="cpu", test_y_channel=False),
        "ssim_yiq": pyiqa.create_metric(
            "ssim",
            device="cpu",
            test_y_channel=True,
            color_space="yiq",
            downsample=False,
            crop_border=0,
        ),
        "lpips_alex": pyiqa.create_metric("lpips", device="cpu", net="alex", version="0.1"),
    }


def evaluate(dataset, pairs, folder, pipeline, metrics, resume):
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    scores = []
    table = folder / "per_image.csv"
    with table.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["input", "reference", *metrics])
        writer.writeheader()
        for index, (source, reference) in enumerate(pairs, 1):
            dest = images / (source.stem + ".png")
            print(f"{dataset} [{index}/{len(pairs)}] {source.name}", flush=True)
            with Image.open(reference) as gt:
                target_size = gt.size
            if resume and dest.is_file():
                with Image.open(dest) as cached:
                    if cached.size != target_size:
                        raise ValueError(f"Cached image has the wrong dimensions: {dest}")
                    cached.verify()
            else:
                with Image.open(source) as image:
                    result = pipeline(prepare_input(image, dataset))
                if result.size != target_size:
                    result = result.resize(target_size, Image.Resampling.BICUBIC)
                tmp = dest.with_suffix(".tmp")
                result.save(tmp, format="PNG")
                tmp.replace(dest)
            row = {
                key: float(metric(str(dest), str(reference))) for key, metric in metrics.items()
            }
            if not all(np.isfinite(value) for value in row.values()):
                raise ValueError(f"Non-finite metric for {source}")
            scores.append(row)
            writer.writerow({"input": source.name, "reference": reference.name, **row})
            stream.flush()
    table.with_suffix(".tmp").replace(table)
    means = {key: statistics.mean(row[key] for row in scores) for key in metrics}
    summary = {"dataset": dataset, "count": len(pairs), **means}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{dataset} ({len(pairs)})", *(f"{k}={v:.6f}" for k, v in means.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Parent of dataset folders"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=COUNTS,
        default=list(COUNTS),
        help="Benchmarks to evaluate (default: all three)",
    )
    parser.add_argument("--flux-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Test only the first N pairs per dataset")
    parser.add_argument("--resume", action="store_true", help="Reuse matching PNGs and rescore")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Specify each dataset only once")
    for path in [
        args.flux_path / "model_index.json",
        args.checkpoint / "default.safetensors",
        args.checkpoint / "iim.pth",
        args.checkpoint / "prior_proj_out.pth",
    ]:
        if not path.is_file():
            parser.error(f"Missing model file: {path}")

    jobs = {}
    for name in args.datasets:
        try:
            pairs = collect_pairs(args.data_root, name, args.limit)
        except ValueError as error:
            parser.error(str(error))
        folder = args.output / name
        protocol = {
            "dataset": name,
            "data_root": str(args.data_root.resolve()),
            "flux_path": str(args.flux_path.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "input_factor": FIVEK_FACTOR if name == "FiveK" else 1.0,
            "pairs": [[x.name, y.name] for x, y in pairs],
        }
        manifest = folder / "protocol.json"
        if folder.exists():
            if not args.resume or not manifest.is_file():
                parser.error(
                    f"{folder} already exists. Use a new output directory or --resume."
                )
            if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
                parser.error(f"Run settings differ for {name}. Choose a new output directory.")
        jobs[name] = (pairs, folder, manifest, protocol)

    from ugprior.pipeline import UGPriorPipeline

    metrics = create_metrics()
    pipeline = UGPriorPipeline(args.flux_path.resolve(), args.checkpoint.resolve())
    for name, (pairs, folder, manifest, protocol) in jobs.items():
        folder.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            manifest.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        evaluate(name, pairs, folder, pipeline, metrics, args.resume)


if __name__ == "__main__":
    main()
