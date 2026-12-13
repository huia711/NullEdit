import argparse
from pathlib import Path

import torch
from PIL import Image

from encoders import ConditionEncoder
from prompts import DEFAULT_PROMPTS
from protection import protect


def main():
    parser = argparse.ArgumentParser(description="Protect an image with NullEdit.")
    parser.add_argument("--editor", choices=("step1x", "qwen"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local model directory")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New PNG file")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--epsilon", type=int, default=16, help="Maximum change in 8-bit levels")
    parser.add_argument("--prompts", type=Path, help="UTF-8 file with one instruction per line")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.model.is_dir():
        parser.error("--model must point to a local model directory")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("--output must be a new .png file")
    if args.steps < 1 or not 0 <= args.epsilon <= 255:
        parser.error("--steps must be positive and --epsilon must be in [0, 255]")
    prompts = DEFAULT_PROMPTS
    if args.prompts:
        lines = args.prompts.read_text(encoding="utf-8").splitlines()
        prompts = [line.strip() for line in lines if line.strip()]
        if not prompts:
            parser.error("The prompt file is empty")

    torch.manual_seed(42)
    with Image.open(args.input) as source:
        encoder = ConditionEncoder(args.editor, args.model, torch.device(args.device))
        result = protect(encoder, source, prompts, steps=args.steps, epsilon=args.epsilon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        result.save(output, format="PNG")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
