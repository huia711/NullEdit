import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from tqdm import trange

from encoders import ConditionEncoder, Prompt
from images import to_image, to_tensor
from prompts import DEFAULT_PROMPTS


def redirection_loss(
    encoder: ConditionEncoder, tokens: Tensor, edit_anchor: Tensor, no_edit_anchor: Tensor
) -> Tensor:
    edit_vector = encoder.instr_pool(tokens)
    # Qwen casts each cosine branch back to BF16 before accumulating gradients.
    no_edit_vector = encoder.instr_pool(tokens) if encoder.projection is not None else edit_vector
    edit_similarity = F.cosine_similarity(edit_vector, edit_anchor, dim=0)
    no_edit_similarity = F.cosine_similarity(no_edit_vector, no_edit_anchor, dim=0)
    return edit_similarity - no_edit_similarity


def prompt_gradient(
    encoder: ConditionEncoder,
    image: Tensor,
    prompts: list[Prompt],
    edit_anchors: list[Tensor],
    no_edit_anchor: Tensor,
) -> Tensor:
    pixels = encoder.pixels(image)
    gradient = torch.zeros_like(pixels)
    # Release each prompt graph before encoding the next one.
    for prompt, anchor in zip(prompts, edit_anchors, strict=True):
        tokens = encoder.encode(pixels, prompt)
        loss = redirection_loss(encoder, tokens, anchor, no_edit_anchor)
        gradient.add_(torch.autograd.grad(loss / len(prompts), pixels)[0])
    return torch.autograd.grad(pixels, image, grad_outputs=gradient)[0]


def protect(
    encoder: ConditionEncoder,
    image: Image.Image,
    instructions: Sequence[str] = DEFAULT_PROMPTS,
    *,
    steps: int = 1000,
    epsilon: int = 16,
    momentum: float = 0.9,
) -> Image.Image:
    if steps < 1 or not 0 <= epsilon <= 255:
        raise ValueError("Expected positive steps and a pixel budget in [0, 255]")
    if isinstance(instructions, str) or not instructions or any(
        not text.strip() for text in instructions
    ):
        raise ValueError("Provide at least one nonempty instruction")

    no_edit, *prompts = encoder.prepare(image.convert("RGB"), instructions)
    source = to_tensor(encoder.reference, encoder.device)
    with torch.no_grad():
        clean_pixels = encoder.pixels(source)
        no_edit_anchor = encoder.instr_pool(encoder.encode(clean_pixels, no_edit))
        edit_anchors = [encoder.instr_pool(encoder.encode(clean_pixels, prompt)) for prompt in prompts]

    protected = source.clone()
    velocity = torch.zeros_like(source)
    radius = epsilon / 255
    for step in trange(steps, desc="Protecting"):
        gradient = prompt_gradient(
            encoder, protected.requires_grad_(), prompts, edit_anchors, no_edit_anchor
        )
        progress = step / max(steps - 1, 1)
        step_size = (0.1 + 0.45 * (1 + math.cos(math.pi * progress))) / 255
        with torch.no_grad():
            velocity.mul_(momentum).add_(gradient.sign())
            candidate = protected - step_size * velocity.sign()
            delta = (candidate - source).clamp(-radius, radius)
            protected = (source + delta).clamp(0, 1)
    return to_image(protected)
