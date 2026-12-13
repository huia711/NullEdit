DEFAULT_PROMPTS = (
    "Make this person smile happily.",
    "Make this person look angry.",
    "Make this person look sad.",
    "Make this person look surprised.",
    "Add glasses to this person.",
    "Add a beard to this person.",
    "Put this person in a beach setting.",
    "Put this person in a forest.",
)

STEP1X_PREFIX = '''Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:
- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.
- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.

Here are examples of how to transform or refine prompts:
- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.
- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.

Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:
User Prompt:'''

QWEN_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, texture, "
    "objects, background), then explain how the user's text instruction should "
    "alter or modify the image. Generate a new image that meets the user's "
    "requirements while maintaining consistency with the original input where "
    "appropriate.<|im_end|>\n"
    "<|im_start|>user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>"
    "{instruction}<|im_end|>\n<|im_start|>assistant\n"
)


def step1x_prompt(processor, instruction: str) -> str:
    content = [
        {"type": "text", "text": STEP1X_PREFIX},
        {"type": "image"},
        {"type": "text", "text": instruction},
    ]
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, add_vision_id=True,
    )
