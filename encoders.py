import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from torch import Tensor
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor

from images import qwen_pixels, resize, step1x_pixels
from prompts import QWEN_TEMPLATE, step1x_prompt


@dataclass(frozen=True)
class Prompt:
    ids: Tensor
    mask: Tensor
    span: slice


def instruction_span(ids: Tensor, vision_end: int, turn_end: int, limit: int) -> slice:
    tokens = ids.tolist()
    if tokens.count(vision_end) != 1:
        raise ValueError("Expected a single reference image")
    start = tokens.index(vision_end) + 1
    stop = tokens.index(turn_end, start)
    if stop <= start or stop > limit:
        raise ValueError("Instruction is empty or exceeds the editor context window")
    return slice(start, stop)


class TextProjection:
    def __init__(self, folder: Path, device: torch.device, dtype: torch.dtype):
        filename = "diffusion_pytorch_model.safetensors"
        index = folder / f"{filename}.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}

        def load(key: str) -> Tensor:
            path = folder / shards.get(key, filename)
            with safe_open(path, framework="pt", device="cpu") as weights:
                return weights.get_tensor(key).to(device=device, dtype=dtype)

        self.scale = load("txt_norm.weight")
        self.weight = load("txt_in.weight")
        self.bias = load("txt_in.bias")

    def __call__(self, hidden: Tensor) -> Tensor:
        variance = hidden.float().square().mean(dim=-1, keepdim=True)
        normalized = (hidden * torch.rsqrt(variance + 1e-6)).to(self.scale.dtype)
        return F.linear(normalized * self.scale, self.weight, self.bias)


class ConditionEncoder:
    def __init__(self, editor: str, model_path: Path, device: torch.device):
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.projection = None
        if editor == "step1x":
            self.no_edit = "."
            self.offset, self.max_length = 217, 640
            self.processor = AutoProcessor.from_pretrained(
                model_path, min_pixels=256 * 28**2, max_pixels=324 * 28**2,
                use_fast=True, local_files_only=True,
            )
            encoder_path = model_path
        elif editor == "qwen":
            self.no_edit = " "
            self.offset, self.max_length = 64, 1024
            self.processor = Qwen2VLProcessor.from_pretrained(
                model_path / "processor", local_files_only=True
            )
            self.projection = TextProjection(model_path / "transformer", device, self.dtype)
            encoder_path = model_path / "text_encoder"
        else:
            raise ValueError(f"Unknown editor: {editor}")

        encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            encoder_path, dtype=self.dtype, attn_implementation="sdpa",
            local_files_only=True, use_safetensors=True,
        )
        self.model = encoder.model.eval().requires_grad_(False).to(device)
        self.vision_end = encoder.config.vision_end_token_id
        self.turn_end = encoder.config.eos_token_id

    def prepare(self, image: Image.Image, instructions: Sequence[str]) -> list[Prompt]:
        if self.projection is None:
            self.reference = resize(image, 512, 8)
            condition = self.reference
        else:
            self.reference = resize(image, 1024, 16)
            condition = resize(self.reference, 384, 32)

        self.condition_size = condition.size
        prompts = []
        for instruction in [self.no_edit, *instructions]:
            if self.projection is None:
                text = step1x_prompt(self.processor, instruction)
            else:
                text = QWEN_TEMPLATE.format(instruction=instruction)
            inputs = self.processor(text=[text], images=[condition], return_tensors="pt")
            span = instruction_span(
                inputs.input_ids[0, self.offset:], self.vision_end, self.turn_end, self.max_length
            )
            prompts.append(Prompt(
                inputs.input_ids.to(self.device), inputs.attention_mask.to(self.device), span
            ))
        self.grid = inputs.image_grid_thw.to(self.device)
        _, rows, columns = inputs.image_grid_thw[0].tolist()
        self.pixel_size = (rows * 14, columns * 14)
        return prompts

    def pixels(self, image: Tensor) -> Tensor:
        if self.projection is None:
            return step1x_pixels(image, self.pixel_size)
        return qwen_pixels(image, self.processor, self.condition_size, self.pixel_size)

    def encode(self, pixels: Tensor, prompt: Prompt) -> Tensor:
        output = self.model(
            input_ids=prompt.ids,
            attention_mask=prompt.mask,
            pixel_values=pixels.to(self.dtype),
            image_grid_thw=self.grid,
            use_cache=False,
        )
        hidden = output.last_hidden_state[0, self.offset : self.offset + self.max_length]
        if self.projection is not None:
            # Project the full editor context before pooling to preserve BF16 numerics.
            hidden = self.projection(hidden)
        return hidden[prompt.span]

    def instr_pool(self, tokens: Tensor) -> Tensor:
        if self.projection is not None:
            tokens = tokens.float()
        return tokens.mean(dim=0)
