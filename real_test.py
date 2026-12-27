import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "real_photos"
IMG_SIZE = (224, 224)
THRESHOLD = 0.60
GATE_THRESHOLD = 0.50
EXT = {".jpg", ".jpeg", ".png", ".webp"}

with (BASE_DIR / "class_names_v3.json").open(encoding="utf-8") as f:
    classes = json.load(f)
model = keras.models.load_model(BASE_DIR / "fieldguard_model_v3.keras")

# Prefer gate.json (portable, no sklearn pickle version mismatch); fall back to gate.joblib
gate_json_path = BASE_DIR / "gate.json"
gate_joblib_path = BASE_DIR / "gate.joblib"
gate_mode = None
gate_data = None
gate_clf = None
fe = None

if gate_json_path.exists():
    with gate_json_path.open(encoding="utf-8") as f:
        gd = json.load(f)
    gate_data = {
        "coef": np.asarray(gd["coef"], dtype=np.float32),
        "intercept": float(gd["intercept"]),
    }
    gate_mode = "json"
elif gate_joblib_path.exists():
    import joblib
    gate_clf = joblib.load(gate_joblib_path)
    gate_mode = "joblib"

if gate_mode is not None:
    gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    fe = keras.Model(model.input, [model.output, gap.output])
    print(f"Using gate from: gate.{gate_mode}")
else:
    print("No gate file found; running without unsupported-leaf gate.")


def get_gate_prob(feat: np.ndarray) -> float:
    if gate_mode == "json":
        z = float(np.clip(np.dot(feat, gate_data["coef"]) + gate_data["intercept"], -50.0, 50.0))
        return float(1.0 / (1.0 + np.exp(-z)))
    if gate_mode == "joblib":
        return float(gate_clf.predict_proba(np.expand_dims(feat, 0))[0, 1])
    return 1.0


stats = {}
if not REAL_DIR.is_dir():
    print("real_photos/ directory not found.")
    raise SystemExit(0)

for folder in sorted(REAL_DIR.iterdir()):
    if not folder.is_dir():
        continue
    label = folder.name
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        try:
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize(IMG_SIZE)
            arr = np.expand_dims(np.asarray(img, dtype=np.float32), 0)
        except Exception as e:
            print("skip", p.name, e)
            continue

        if fe is not None:
            probs_batch, feats_batch = fe.predict(arr, verbose=0)
            probs = probs_batch[0]
            gp = get_gate_prob(feats_batch[0])
        else:
            probs = model.predict(arr, verbose=0)[0]
            gp = 1.0

        top = np.argsort(probs)[::-1][:3]
        best, conf = classes[top[0]], float(probs[top[0]])
        if gp < GATE_THRESHOLD:
            decision = "UNSUPPORTED"
        elif conf < THRESHOLD:
            decision = "UNSURE"
        else:
            decision = best
        ok = (decision == label) if label != "unsupported" else decision in ("UNSUPPORTED", "UNSURE")
        s = stats.setdefault(label, [0, 0])
        s[0] += int(ok)
        s[1] += 1
        top3_str = ", ".join(f"{classes[i]} {probs[i]:.0%}" for i in top)
        print(f"{'OK ' if ok else 'BAD'} true={label} | pred={decision} ({conf:.0%}) gate={gp:.2f} | top3={top3_str} | {p.name}")

print("\n=== Summary ===")
tot_ok = tot = 0
for k, (a, b) in stats.items():
    print(f"{k}: {a}/{b}")
    tot_ok += a
    tot += b
if tot:
    print(f"Overall: {tot_ok}/{tot} = {tot_ok/tot:.0%}")
else:
    print("No photos found in real_photos/ yet.")