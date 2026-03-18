import os
import torch
from diffusers import StableDiffusionPipeline

out_dir = "/data/lishiyu/proj/oft_project/assets/before"
os.makedirs(out_dir, exist_ok=True)

prompts = [
    "a photo of sks dog",
    "a photo of sks dog on a wooden chair",
    "a photo of sks dog in the snow",
    "a photo of sks dog in a street, highly detailed",
]

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

generator = torch.Generator(device="cuda").manual_seed(42)

for i, prompt in enumerate(prompts):
    image = pipe(prompt, num_inference_steps=30, guidance_scale=7.5, generator=generator).images[0]
    image.save(os.path.join(out_dir, f"{i+1}.png"))
    print(f"saved {i+1}: {prompt}")