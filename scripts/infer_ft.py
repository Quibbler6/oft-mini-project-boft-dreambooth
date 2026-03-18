import os
import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel

out_dir = "/data/lishiyu/proj/oft_project/assets/after"
os.makedirs(out_dir, exist_ok=True)

base_model = "runwayml/stable-diffusion-v1-5"
adapter_path = "/data/lishiyu/proj/oft_project/outputs/boft_sd15_dog/unet/400/boft_dog"

prompts = [
    "a photo of sks dog",
    "a photo of sks dog on a wooden chair",
    "a photo of sks dog in the snow",
    "a photo of sks dog in a street, highly detailed",
]

pipe = StableDiffusionPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float32,
    safety_checker=None,
).to("cuda")

pipe.unet = PeftModel.from_pretrained(pipe.unet, adapter_path)
pipe.unet.eval()

generator = torch.Generator(device="cuda").manual_seed(42)

for i, prompt in enumerate(prompts, start=1):
    image = pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5,
        generator=generator,
    ).images[0]
    save_path = os.path.join(out_dir, f"{i}.png")
    image.save(save_path)
    print(f"saved {save_path}: {prompt}")