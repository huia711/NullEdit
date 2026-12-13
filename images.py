import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor


def resize(image: Image.Image, resolution: int, alignment: int) -> Image.Image:
    scale = resolution / math.sqrt(image.width * image.height)
    size = tuple(max(1, round(side * scale / alignment)) * alignment for side in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def to_tensor(image: Image.Image, device: torch.device) -> Tensor:
    pixels = torch.from_numpy(np.array(image)).to(device=device, dtype=torch.float32)
    return pixels.permute(2, 0, 1).unsqueeze(0).div_(255)


def to_image(pixels: Tensor) -> Image.Image:
    rgb = pixels.detach()[0].permute(1, 2, 0).clamp(0, 1).mul(255).round()
    return Image.fromarray(rgb.to(device="cpu", dtype=torch.uint8).numpy())


def pack_patches(image: Tensor) -> Tensor:
    mean = image.new_tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = image.new_tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    normalized = (image - mean) / std
    height, width = image.shape[-2:]
    # Qwen2.5-VL packs two identical frames and groups 2x2 spatial patches.
    patches = normalized.expand(2, -1, -1, -1).reshape(
        2, 3, height // 28, 2, 14, width // 28, 2, 14
    )
    return patches.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(-1, 3 * 2 * 14 * 14)


def step1x_pixels(image: Tensor, size: tuple[int, int]) -> Tensor:
    resized = F.interpolate(image, size, mode="bilinear", align_corners=False)
    return pack_patches(resized)


def qwen_pixels(
    image: Tensor, processor, condition_size: tuple[int, int], size: tuple[int, int]
) -> Tensor:
    condition = to_image(image).resize(condition_size, Image.Resampling.LANCZOS)
    inputs = processor.image_processor(images=[condition], return_tensors="pt")
    exact = inputs.pixel_values.to(image)
    if not image.requires_grad:
        return exact

    # Keep the native forward pass and differentiate through the two resize operations.
    proxy = image
    for target in (condition_size[::-1], size):
        proxy = F.interpolate(proxy, target, mode="bicubic", align_corners=False, antialias=True)
    patches = pack_patches(proxy)
    return exact + (patches - patches.detach())
