import json
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = "data/color"
IMG_SIZE = (224, 224)
BATCH = 32

classes = json.load(open("class_names.json"))
model = keras.models.load_model("fieldguard_model_ft.keras")

# Training lo vaadina same seed, shuffle default (True) => same validation split
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)

# Labels and predictions oke loop lo (order mismatch avvakunda)
y_true, y_pred = [], []
for x, y in val_ds:
    p = model.predict(x, verbose=0)
    y_true.extend(y.numpy())
    y_pred.extend(np.argmax(p, axis=1))

short = [c.replace("___", " ")[:28] for c in classes]
labels = list(range(len(short)))
print(classification_report(y_true, y_pred, labels=labels,
                            target_names=short, zero_division=0))

cm = confusion_matrix(y_true, y_pred, labels=labels)
plt.figure(figsize=(11, 9))
plt.imshow(cm, cmap="Blues")
plt.xticks(labels, short, rotation=90, fontsize=7)
plt.yticks(labels, short, fontsize=7)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion matrix")
plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")
