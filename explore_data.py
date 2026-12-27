import random
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
CROPS = ("Tomato", "Potato", "Pepper")
EXT = {".jpg", ".jpeg", ".png", ".webp"}

# 1. Mana 15 classes teesuko
classes = sorted(
    d.name for d in DATA_DIR.iterdir()
    if d.is_dir() and d.name.startswith(CROPS)
)
print("Total classes:", len(classes))

# 2. Class balance bar chart
counts = [
    sum(1 for p in (DATA_DIR / c).iterdir() if p.is_file() and p.suffix.lower() in EXT)
    for c in classes
]
plt.figure(figsize=(10, 6))
plt.barh(classes, counts)
plt.xlabel("Number of images")
plt.title("Class balance")
plt.tight_layout()
plt.savefig(BASE_DIR / "class_balance.png")
print("Saved class_balance.png")

# 3. Prathi class nundi 1 sample image
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for ax, c in zip(axes.flatten(), classes):
    imgs = [p for p in (DATA_DIR / c).iterdir() if p.is_file() and p.suffix.lower() in EXT]
    ax.imshow(Image.open(random.choice(imgs)))
    ax.set_title(c.replace("___", "\n"), fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(BASE_DIR / "samples.png")
print("Saved samples.png")