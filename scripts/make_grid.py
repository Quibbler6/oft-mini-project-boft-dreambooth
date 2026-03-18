import os
from PIL import Image, ImageDraw

before_dir = "/data/lishiyu/proj/oft_project/assets/before"
after_dir = "/data/lishiyu/proj/oft_project/assets/after"
out_path = "/data/lishiyu/proj/oft_project/assets/grids/before_after_grid.png"

before = [Image.open(os.path.join(before_dir, f"{i}.png")).convert("RGB") for i in range(1, 5)]
after = [Image.open(os.path.join(after_dir, f"{i}.png")).convert("RGB") for i in range(1, 5)]

w, h = before[0].size
canvas = Image.new("RGB", (4 * w, 2 * h + 40), "white")
draw = ImageDraw.Draw(canvas)
draw.text((10, 10), "Before Finetuning", fill="black")
draw.text((10, h + 20), "After Finetuning", fill="black")

for i, img in enumerate(before):
    canvas.paste(img, (i * w, 40))
for i, img in enumerate(after):
    canvas.paste(img, (i * w, h + 40))

canvas.save(out_path)
print(f"saved grid to {out_path}")