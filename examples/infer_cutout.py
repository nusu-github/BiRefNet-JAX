"""Example: High-resolution foreground cutout with BiRefNet-JAX and blur-fusion refinement.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python examples/infer_cutout.py \
        --input photo.jpg --output cutout.png --model BiRefNet_lite
"""

import argparse
from pathlib import Path

from PIL import Image

from birefnet_jax.inference import BiRefNetPredictor, PredictorConfig
from birefnet_jax.types import Precision


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BiRefNet-JAX RGBA foreground cutout.")
    parser.add_argument("--input", required=True, type=Path, help="Input RGB image path.")
    parser.add_argument("--output", required=True, type=Path, help="Output RGBA PNG path.")
    parser.add_argument("--mask-output", default=None, type=Path, help="Optional alpha mask PNG.")
    parser.add_argument("--model", default="BiRefNet_lite", type=str, help="Pretrained model name.")
    parser.add_argument("--height", default=1024, type=int, help="Model input height.")
    parser.add_argument("--width", default=1024, type=int, help="Model input width.")
    parser.add_argument(
        "--precision",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
        help="Inference precision.",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Disable blur-fusion foreground color estimation.",
    )
    args = parser.parse_args()

    config = PredictorConfig(
        input_size=(args.height, args.width),
        precision=Precision(args.precision),
        refine_foreground=not args.no_refine,
    )
    predictor = BiRefNetPredictor.from_pretrained(args.model, config=config)

    if args.mask_output is not None:
        mask_u8 = predictor.predict_mask(args.input, as_uint8=True)
        args.mask_output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask_u8, mode="L").save(args.mask_output)

    rgba = predictor.predict_rgba(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(args.output)
    print(f"Saved RGBA cutout ({rgba.shape[1]}x{rgba.shape[0]}) -> {args.output}")


if __name__ == "__main__":
    main()
