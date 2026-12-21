import json
import numpy as np
from collections import defaultdict
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = "data/color"
IMG_SIZE = (224, 224)
BATCH = 32

classes = json.load(open("class_names_v2.json"))
model = keras.models.load_model("fieldguard_model_v2.keras")

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)

y_true, y_pred = [], []
for x, y in val_ds:
    p = model.predict(x, verbose=0)
    y_true.extend(y.numpy())
    y_pred.extend(np.argmax(p, axis=1))

short = [c.replace("___", " ")[:30] for c in classes]
labels = list(range(len(classes)))
print(classification_report(y_true, y_pred, labels=labels,
                            target_names=short, zero_division=0))

# Crop-wise accuracy
ok, tot = defaultdict(int), defaultdict(int)
for t, p in zip(y_true, y_pred):
    crop = classes[t].split("___")[0].split(",")[0]
    tot[crop] += 1
    ok[crop] += int(t == p)
print("\nCrop-wise accuracy:")
for crop in sorted(tot):
    print(f"  {crop:10s} {ok[crop]/tot[crop]:.2%}  ({tot[crop]} images)")

cm = confusion_matrix(y_true, y_pred, labels=labels)
plt.figure(figsize=(14, 12))
plt.imshow(cm, cmap="Blues")
plt.xticks(labels, short, rotation=90, fontsize=6)
plt.yticks(labels, short, fontsize=6)
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Confusion matrix (v2)")
plt.colorbar(); plt.tight_layout()
plt.savefig("confusion_matrix_v2.png")
print("Saved confusion_matrix_v2.png")
