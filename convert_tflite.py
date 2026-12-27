import json
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
IMG_SIZE = (224, 224)
EXT = {".jpg", ".jpeg", ".png", ".webp"}

model = keras.models.load_model(BASE_DIR / "fieldguard_model_v3.keras")
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
multi = keras.Model(model.input, [model.output, gap.output])

conv = tf.lite.TFLiteConverter.from_keras_model(multi)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
tfl = conv.convert()

tflite_path = BASE_DIR / "fieldguard.tflite"
tflite_path.write_bytes(tfl)
print(f"Saved fieldguard.tflite ({len(tfl)/1e6:.1f} MB)")

# Verify Keras vs TFLite agreement across 1 sample image per class
with (BASE_DIR / "class_names_v3.json").open(encoding="utf-8") as f:
    classes = json.load(f)

it = tf.lite.Interpreter(model_content=tfl)
it.allocate_tensors()
in_idx = it.get_input_details()[0]["index"]
prob_idx = next(
    d["index"] for d in it.get_output_details() if d["shape"][-1] == len(classes)
)

agree = 0
total = 0
max_diff = 0.0
for c in classes:
    folder = DATA_DIR / c
    if not folder.is_dir():
        continue
    imgs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not imgs:
        continue
    img = ImageOps.exif_transpose(Image.open(imgs[0])).convert("RGB").resize(IMG_SIZE)
    x = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
    kp = model.predict(x, verbose=0)[0]
    it.set_tensor(in_idx, x)
    it.invoke()
    tp = it.get_tensor(prob_idx)[0]
    agree += int(kp.argmax() == tp.argmax())
    max_diff = max(max_diff, float(np.abs(kp - tp).max()))
    total += 1

print(f"Keras vs TFLite agreement: {agree}/{total} | max prob diff: {max_diff:.6f}")

# Export gate.json from gate.joblib only if joblib exists and is newer than gate.json
joblib_path = BASE_DIR / "gate.joblib"
gate_json_path = BASE_DIR / "gate.json"
if joblib_path.exists() and (
    not gate_json_path.exists() or joblib_path.stat().st_mtime > gate_json_path.stat().st_mtime
):
    import joblib
    g = joblib.load(joblib_path)
    with gate_json_path.open("w", encoding="utf-8") as f:
        json.dump({"coef": g.coef_[0].tolist(), "intercept": float(g.intercept_[0])}, f)
    print("Exported updated gate.json from gate.joblib")
elif gate_json_path.exists():
    print("gate.json is already up to date")

# Copy all assets needed by the mobile app into app_assets/
assets_dir = BASE_DIR / "app_assets"
assets_dir.mkdir(exist_ok=True)
asset_files = [
    "fieldguard.tflite",
    "class_names_v3.json",
    "recovery_advice.json",
    "recovery_advice_te.json",
    "recovery_advice_hi.json",
    "recovery_advice_pa.json",
    "gate.json",
]
for fn in asset_files:
    src = BASE_DIR / fn
    if src.exists():
        shutil.copy2(src, assets_dir / fn)
print("Copied to app_assets:", sorted(p.name for p in assets_dir.iterdir()))