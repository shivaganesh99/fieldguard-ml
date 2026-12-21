import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = "data/color"
CROPS = ("Tomato", "Potato", "Pepper")

# 1. Mana 15 classes teesuko
classes = sorted(
    c for c in os.listdir(DATA_DIR)
    if c.startswith(CROPS)
)
print("Total classes:", len(classes))

# 2. Class balance bar chart
counts = [len(os.listdir(os.path.join(DATA_DIR, c))) for c in classes]
plt.figure(figsize=(10, 6))
plt.barh(classes, counts)
plt.xlabel("Number of images")
plt.title("Class balance")
plt.tight_layout()
plt.savefig("class_balance.png")
print("Saved class_balance.png")

# 3. Prathi class nundi 1 sample image
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for ax, c in zip(axes.flatten(), classes):
    folder = os.path.join(DATA_DIR, c)
    img_name = random.choice(os.listdir(folder))
    ax.imshow(Image.open(os.path.join(folder, img_name)))
    ax.set_title(c.replace("___", "\n"), fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig("samples.png")
print("Saved samples.png")
