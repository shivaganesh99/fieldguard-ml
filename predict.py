import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
THRESHOLD = 0.60

with (BASE_DIR / "class_names.json").open(encoding="utf-8") as f:
    classes = json.load(f)
with (BASE_DIR / "recovery_advice.json").open(encoding="utf-8") as f:
    advice = json.load(f)
model = keras.models.load_model(BASE_DIR / "fieldguard_model_ft.keras")


def predict(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    return [(classes[i], float(probs[i])) for i in top]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        raise SystemExit(1)
    results = predict(sys.argv[1])
    best, conf = results[0]
    print(f"\nTop prediction: {best} ({conf:.0%})")
    print("Other possibilities:", ", ".join(f"{c} ({p:.0%})" for c, p in results[1:]))
    if conf < THRESHOLD:
        print("\nNot sure. Please retake a clear, close photo of one leaf in good light.")
    else:
        a = advice[best]
        print(f"\n{a['name']}")
        print("Symptoms  :", a["symptoms"])
        print("Treatment :", a["treatment"])
        print("Prevention:", a["prevention"])
        print("\nNote: General guidance only. Confirm spray/dose with your local agriculture officer (KVK).")