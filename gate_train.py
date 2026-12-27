import json
import random
import shutil
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
IMG_SIZE = (224, 224)
PER_CLASS = 120
EXT = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 0
random.seed(SEED)

with (BASE_DIR / "class_names_v3.json").open(encoding="utf-8") as f:
    classes = json.load(f)
supported = set(classes)
others = [
    d.name for d in sorted(DATA_DIR.iterdir())
    if d.is_dir() and d.name not in supported
]
print("Unsupported (negative) classes:", len(others))

model = keras.models.load_model(BASE_DIR / "fieldguard_model_v3.keras")
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
fe = keras.Model(model.input, gap.output)


def files_of(folder: Path, cap=None):
    fs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT]
    random.shuffle(fs)
    return fs[:cap] if cap else fs


items = []
for c in classes:
    items += [(p, 1) for p in files_of(DATA_DIR / c, PER_CLASS)]
for c in others:
    items += [(p, 0) for p in files_of(DATA_DIR / c, PER_CLASS)]

train_items, test_items = train_test_split(
    items, test_size=0.2, stratify=[lab for _, lab in items], random_state=SEED
)

# Split extra negative photos BEFORE oversampling to avoid train/test leakage
other_dir = BASE_DIR / "other_photos"
if other_dir.is_dir():
    extra = files_of(other_dir)
    print("Extra other_photos:", len(extra))
    if len(extra) >= 2:
        ex_tr, ex_te = train_test_split(extra, test_size=0.2, random_state=SEED)
    else:
        ex_tr, ex_te = extra, []
    train_items += [(p, 0) for p in ex_tr] * 3
    test_items += [(p, 0) for p in ex_te]

print(f"Train images: {len(train_items)} | Test images: {len(test_items)}")


def extract(pairs):
    xs, ys = [], []
    batch, labels = [], []

    def flush():
        if batch:
            xs.append(fe.predict(np.stack(batch), verbose=0))
            ys.extend(labels)
            batch.clear()
            labels.clear()

    for i, (p, lab) in enumerate(pairs):
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize(IMG_SIZE)
        batch.append(np.asarray(img, dtype=np.float32))
        labels.append(lab)
        if len(batch) == 32:
            flush()
        if i % 500 == 0:
            print(i, "/", len(pairs))
    flush()
    return np.concatenate(xs), np.array(ys)


print("Extracting train features...")
Xtr, ytr = extract(train_items)
print("Extracting test features...")
Xte, yte = extract(test_items)

clf = LogisticRegression(max_iter=3000, class_weight="balanced")
clf.fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte), target_names=["unsupported", "supported"]))

joblib_path = BASE_DIR / "gate.joblib"
json_path = BASE_DIR / "gate.json"
joblib.dump(clf, joblib_path)
with json_path.open("w", encoding="utf-8") as f:
    json.dump({"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}, f)

assets_dir = BASE_DIR / "app_assets"
if assets_dir.is_dir():
    shutil.copy2(json_path, assets_dir / "gate.json")

print("Saved gate.joblib and synced gate.json")