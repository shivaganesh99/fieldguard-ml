import json
import random
import shutil
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
OTHER_DIR = BASE_DIR / "other_photos"
IMG_SIZE = (224, 224)
PER_CLASS = 120
OTHER_AUG_COPIES = 6        # augmented outdoor views per real negative photo
OTHER_SAMPLE_WEIGHT = 4.0   # emphasizes outdoor negatives without crushing supported leaves
EXT = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 0
random.seed(SEED)
rng = np.random.default_rng(SEED)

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
    fs = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in EXT]
    random.shuffle(fs)
    return fs[:cap] if cap else fs


def augment_pil(im: Image.Image) -> Image.Image:
    out = im
    if rng.random() < 0.5:
        out = ImageOps.mirror(out)
    if rng.random() < 0.4:
        out = ImageOps.flip(out)
    w, h = out.size
    crop_frac = float(rng.uniform(0.68, 0.96))
    cw, ch = max(1, int(w * crop_frac)), max(1, int(h * crop_frac))
    left = int(rng.integers(0, max(1, w - cw + 1)))
    top = int(rng.integers(0, max(1, h - ch + 1)))
    out = out.crop((left, top, left + cw, top + ch))
    out = ImageEnhance.Brightness(out).enhance(float(rng.uniform(0.80, 1.22)))
    out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.85, 1.20)))
    return out.resize(IMG_SIZE)


def extract_from_pil(images):
    xs = []
    for i in range(0, len(images), 32):
        batch = np.stack([np.asarray(im, dtype=np.float32) for im in images[i:i + 32]])
        xs.append(fe.predict(batch, verbose=0))
    return np.concatenate(xs) if xs else np.empty((0, 1280), dtype=np.float32)


def extract_paths(pairs):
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


items = []
for c in classes:
    items += [(p, 1) for p in files_of(DATA_DIR / c, PER_CLASS)]
for c in others:
    items += [(p, 0) for p in files_of(DATA_DIR / c, PER_CLASS)]

train_items, test_items = train_test_split(
    items, test_size=0.2, stratify=[lab for _, lab in items], random_state=SEED
)

print(f"Standard split: train={len(train_items)} | test={len(test_items)}")
print("Extracting train features...")
Xtr_base, ytr_base = extract_paths(train_items)
print("Extracting test features...")
Xte_base, yte_base = extract_paths(test_items)

# Load & augment real-world negative photos from other_photos/
other_paths = files_of(OTHER_DIR) if OTHER_DIR.is_dir() else []
print("Extra other_photos found:", len(other_paths))

if other_paths:
    other_imgs = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in other_paths]
    orig_feats = extract_from_pil([im.resize(IMG_SIZE) for im in other_imgs])

    # Augment each photo into multiple outdoor crops/flips/lighting views
    aug_imgs = []
    aug_owner = []
    for owner_idx, im in enumerate(other_imgs):
        for _ in range(OTHER_AUG_COPIES):
            aug_imgs.append(augment_pil(im))
            aug_owner.append(owner_idx)
    aug_feats = extract_from_pil(aug_imgs)
    aug_owner = np.array(aug_owner)

    # Honest leave-one-out check on other_photos/ (train excludes photo i & its augmentations)
    if len(other_paths) >= 2:
        loo_rejected = 0
        for i, p in enumerate(other_paths):
            keep_orig = np.array([j != i for j in range(len(other_paths))])
            keep_aug = aug_owner != i
            X_ex = np.concatenate([orig_feats[keep_orig], aug_feats[keep_aug]])
            y_ex = np.zeros(len(X_ex), dtype=int)
            X_loo = np.concatenate([Xtr_base, X_ex])
            y_loo = np.concatenate([ytr_base, y_ex])
            sw_loo = np.concatenate([
                np.ones(len(Xtr_base), dtype=np.float32),
                np.full(len(X_ex), OTHER_SAMPLE_WEIGHT, dtype=np.float32),
            ])
            c_loo = LogisticRegression(max_iter=3000, class_weight="balanced")
            c_loo.fit(X_loo, y_loo, sample_weight=sw_loo)
            gp = float(c_loo.predict_proba(orig_feats[i:i + 1])[0, 1])
            verdict = "REJECT" if gp < 0.5 else "PASS"
            loo_rejected += int(gp < 0.5)
            print(f"  LOO unseen {p.name:15s} -> gate={gp:.3f} ({verdict})")
        print(f"Other-photos LOO rejection: {loo_rejected}/{len(other_paths)}")

    X_ex_all = np.concatenate([orig_feats, aug_feats])
    y_ex_all = np.zeros(len(X_ex_all), dtype=int)
    X_fit = np.concatenate([Xtr_base, X_ex_all])
    y_fit = np.concatenate([ytr_base, y_ex_all])
    sw_fit = np.concatenate([
        np.ones(len(Xtr_base), dtype=np.float32),
        np.full(len(X_ex_all), OTHER_SAMPLE_WEIGHT, dtype=np.float32),
    ])
else:
    X_fit, y_fit = Xtr_base, ytr_base
    sw_fit = np.ones(len(Xtr_base), dtype=np.float32)

clf = LogisticRegression(max_iter=3000, class_weight="balanced")
clf.fit(X_fit, y_fit, sample_weight=sw_fit)

print("\n=== Standard Test Set Report (data/color) ===")
print(classification_report(yte_base, clf.predict(Xte_base), target_names=["unsupported", "supported"]))

joblib_path = BASE_DIR / "gate.joblib"
json_path = BASE_DIR / "gate.json"
joblib.dump(clf, joblib_path)
with json_path.open("w", encoding="utf-8") as f:
    json.dump({"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}, f)

assets_dir = BASE_DIR / "app_assets"
if assets_dir.is_dir():
    shutil.copy2(json_path, assets_dir / "gate.json")

print("Saved gate.joblib and synced gate.json")
