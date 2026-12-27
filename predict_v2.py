import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
THRESHOLD = 0.60
GATE_THRESHOLD = 0.50
LESS_RELIABLE = {"Cotton___Curl_Virus", "Cotton___Fusarium_Wilt"}

with (BASE_DIR / "class_names_v3.json").open(encoding="utf-8") as f:
    classes = json.load(f)
with (BASE_DIR / "recovery_advice.json").open(encoding="utf-8") as f:
    advice = json.load(f)
model = keras.models.load_model(BASE_DIR / "fieldguard_model_v3.keras")

gate_path = BASE_DIR / "gate.json"
gate = None
multi_model = model
if gate_path.exists():
    with gate_path.open(encoding="utf-8") as f:
        gd = json.load(f)
    if "coef" in gd and "intercept" in gd:
        gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
        multi_model = keras.Model(model.input, [model.output, gap.output])
        gate = {
            "coef": np.asarray(gd["coef"], dtype=np.float32),
            "intercept": float(gd["intercept"]),
        }


def predict(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
    if gate is not None:
        probs_batch, feats_batch = multi_model.predict(arr, verbose=0)
        probs = probs_batch[0]
        z = float(np.clip(np.dot(feats_batch[0], gate["coef"]) + gate["intercept"], -50.0, 50.0))
        gp = float(1.0 / (1.0 + np.exp(-z)))
    else:
        probs = multi_model.predict(arr, verbose=0)[0]
        gp = 1.0
    top = np.argsort(probs)[::-1][:3]
    return [(classes[i], float(probs[i])) for i in top], gp


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_v2.py <image_path>")
        raise SystemExit(1)
    results, gp = predict(sys.argv[1])
    best, conf = results[0]
    print(f"\nTop prediction: {best} ({conf:.0%}) | gate={gp:.2f}")
    print("Other possibilities:", ", ".join(f"{c} ({p:.0%})" for c, p in results[1:]))
    if gp < GATE_THRESHOLD:
        print("\nThis photo does not look like a supported crop leaf.")
    elif conf < THRESHOLD:
        print("\nNot sure. Please retake a clear, close photo of one leaf in good light.")
    else:
        a = advice[best]
        print(f"\n{a['name']}")
        print("Symptoms  :", a["symptoms"])
        print("Treatment :", a["treatment"])
        print("Prevention:", a["prevention"])
        if best in LESS_RELIABLE or best.startswith("Rice___"):
            print("\nCaution: this crop/disease is less reliable in this app. Check the other possibilities and confirm with an expert.")
        print("\nNote: General guidance only. Confirm spray/dose with your local agriculture officer (KVK).")