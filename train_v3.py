"""
FieldGuard v3 Training Script
Fixes the domain-shift / background-bias problem found in v2:
1. Border-connected white-background replacement (ONLY during training) so flat
   white cutout leaves (e.g. Chilli___*) see realistic soil/foliage/shadow
   backgrounds — without erasing white disease spots (like Powdery Mildew)
   inside the leaf.
2. Stratified 80 / 10 / 10 train / val / held-out test split (no leakage).
3. Capped sqrt class weights (MAX_CLASS_WEIGHT = 4.0) so ultra-small Cotton
   classes do not hijack real outdoor photos.
4. Color/contrast/lighting augmentation + label smoothing (0.05) + EarlyStopping
   + ReduceLROnPlateau.
5. Saves fieldguard_model_v3.keras & class_names_v3.json without overwriting v2.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
CROPS = ("Tomato", "Potato", "Pepper", "Rice", "Chilli", "Cotton")
EXT = {".jpg", ".jpeg", ".png", ".webp"}

IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS_1 = 6
EPOCHS_2 = 12
UNFREEZE_LAST = 50
MAX_CLASS_WEIGHT = 4.0
LABEL_SMOOTHING = 0.05
BG_REPLACE_PROB = 0.85
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def make_realistic_background(rng: np.random.Generator) -> np.ndarray:
    """Generate a natural, out-of-focus soil / foliage / shaded outdoor background."""
    h, w = IMG_SIZE
    style = rng.choice(["soil", "foliage", "mixed", "neutral"])

    if style == "soil":
        c1 = rng.uniform([55, 42, 30], [105, 85, 65])
        c2 = rng.uniform([115, 95, 72], [175, 150, 125])
    elif style == "foliage":
        c1 = rng.uniform([22, 48, 16], [58, 92, 32])
        c2 = rng.uniform([75, 125, 42], [135, 175, 78])
    elif style == "mixed":
        # Blend of warm soil and olive-green foliage
        c1 = rng.uniform([42, 52, 28], [88, 92, 58])
        c2 = rng.uniform([110, 130, 75], [170, 175, 118])
    else:
        # Soft shaded grey/stone/paper-like outdoor backdrop
        v1 = rng.uniform(55, 115)
        v2 = rng.uniform(135, 205)
        c1 = np.array([v1, v1, v1 - rng.uniform(0, 8)])
        c2 = np.array([v2, v2, v2 - rng.uniform(0, 8)])

    # Correlated luminance map (avoids unnatural rainbow/magenta RGB noise)
    small_h, small_w = rng.integers(5, 12), rng.integers(5, 12)
    t_small = np.clip(rng.normal(0.5, 0.30, size=(small_h, small_w)), 0.0, 1.0)
    t = np.asarray(
        Image.fromarray((t_small * 255).astype(np.uint8)).resize(
            (w, h), resample=Image.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    bg = c1[None, None, :] * (1.0 - t[..., None]) + c2[None, None, :] * t[..., None]

    # Subtle mid-frequency pebble / soil / leaf-blur texture (luminance only)
    if rng.random() < 0.8:
        mid_h, mid_w = rng.integers(24, 60), rng.integers(24, 60)
        mid_gray = rng.normal(128.0, rng.uniform(18, 42), size=(mid_h, mid_w))
        mid_up = np.asarray(
            Image.fromarray(np.clip(mid_gray, 0, 255).astype(np.uint8)).resize(
                (w, h), resample=Image.BILINEAR
            ),
            dtype=np.float32,
        ) - 128.0
        bg += mid_up[..., None] * 0.45

    # Sunlight / shadow directional gradient
    if rng.random() < 0.75:
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
        strength = rng.uniform(25, 70)
        bg += grad[..., None] * strength

    return np.clip(bg, 0, 255)


def replace_white_border_bg(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Replace flat near-white cutout backgrounds connected to image borders.
    Interior white pixels (e.g., Powdery Mildew spots inside a leaf) are preserved.
    """
    max_c = img.max(axis=-1)
    min_c = img.min(axis=-1)
    near_white = (min_c >= 210) & ((max_c - min_c) <= 28)

    # Only run if image actually looks like a white cutout (>=15% near-white)
    if near_white.mean() < 0.15:
        return img

    labeled, num = ndi.label(near_white)
    if num == 0:
        return img

    border_labels = np.unique(
        np.concatenate([
            labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]
        ])
    )
    border_labels = border_labels[border_labels != 0]
    if border_labels.size == 0:
        return img

    bg_mask = np.isin(labeled, border_labels)
    if bg_mask.mean() < 0.10:
        return img

    # Soft feathered edge so cutout transition looks natural
    alpha = ndi.gaussian_filter(bg_mask.astype(np.float32), sigma=1.1)[..., None]
    bg = make_realistic_background(rng)

    # Slight leaf-edge shadow blend & overall color match
    out = img * (1.0 - alpha) + bg * alpha
    return np.clip(out, 0, 255).astype(np.float32)


def load_image_train(path_bytes, label):
    path = path_bytes.numpy().decode("utf-8")
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng()
    if rng.random() < BG_REPLACE_PROB:
        arr = replace_white_border_bg(arr, rng)
    return arr, label


def load_image_eval(path_bytes, label):
    path = path_bytes.numpy().decode("utf-8")
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize(IMG_SIZE)
    return np.asarray(img, dtype=np.float32), label


def make_tf_dataset(paths, labels, num_classes, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
        loader = load_image_train
    else:
        loader = load_image_eval

    def _map(p, y):
        img, lab = tf.py_function(loader, [p, y], [tf.float32, tf.int32])
        img.set_shape(IMG_SIZE + (3,))
        lab.set_shape(())
        if training:
            # Mild color/lighting augmentation (outside saved model)
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, max_delta=32.0)
            img = tf.image.random_contrast(img, lower=0.75, upper=1.25)
            img = tf.image.random_saturation(img, lower=0.75, upper=1.30)
            img = tf.image.random_hue(img, max_delta=0.04)
            img = tf.clip_by_value(img, 0.0, 255.0)
        return img, tf.one_hot(lab, num_classes)

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)
    return ds


def collect_data():
    classes = sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and d.name.startswith(CROPS)
    )
    paths, labels = [], []
    counts = []
    for idx, c in enumerate(classes):
        imgs = sorted(
            str(p) for p in (DATA_DIR / c).iterdir()
            if p.is_file() and p.suffix.lower() in EXT
        )
        counts.append(len(imgs))
        paths.extend(imgs)
        labels.extend([idx] * len(imgs))
    return classes, paths, labels, np.array(counts, dtype=np.float32)


def build_model(num_classes: int):
    # Mild geometric augmentation kept in model (inactive during inference)
    augment = keras.Sequential([
        layers.RandomRotation(0.18),
        layers.RandomZoom(0.18),
        layers.RandomTranslation(0.08, 0.08),
    ], name="geom_augment")

    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def main():
    classes, paths, labels, counts = collect_data()
    num_classes = len(classes)
    print(f"Classes: {num_classes} | Total images: {len(paths)}")

    with (BASE_DIR / "class_names_v3.json").open("w", encoding="utf-8") as f:
        json.dump(classes, f)

    # Stratified 80 / 10 / 10 split (train / val / held-out test)
    p_tr, p_tmp, y_tr, y_tmp = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=SEED
    )
    p_val, p_te, y_val, y_te = train_test_split(
        p_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )
    print(f"Split: train={len(p_tr)} | val={len(p_val)} | test={len(p_te)}")

    # Capped sqrt class weights to avoid over-biasing ultra-small Cotton classes
    raw_w = np.sqrt(counts.max() / counts)
    capped_w = np.minimum(raw_w, MAX_CLASS_WEIGHT)
    class_weight = {i: float(w) for i, w in enumerate(capped_w)}
    print("\nCapped class weights (Chilli & Cotton):")
    for i, c in enumerate(classes):
        if c.startswith(("Chilli", "Cotton")):
            print(f"  {c:35s} count={int(counts[i]):4d} weight={class_weight[i]:.2f} (raw={raw_w[i]:.2f})")

    train_ds = make_tf_dataset(p_tr, y_tr, num_classes, training=True)
    val_ds = make_tf_dataset(p_val, y_val, num_classes, training=False)
    test_ds = make_tf_dataset(p_te, y_te, num_classes, training=False)

    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
    model, base = build_model(num_classes)

    # Phase 1: train classification head
    phase1_path = BASE_DIR / "phase1_v3.keras"
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    print("\n=== Phase 1: head train ===")
    if phase1_path.exists():
        print("Phase 1 already done, loading phase1_v3.keras")
        model = keras.models.load_model(phase1_path)
        base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    else:
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS_1,
            class_weight=class_weight,
        )
        model.save(phase1_path)
        print("Saved phase1_v3.keras")

    # Phase 2: fine-tune top MobileNetV2 layers (keep BatchNorm frozen)
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAST]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    model_path = BASE_DIR / "fieldguard_model_v3.keras"
    model.compile(
        optimizer=keras.optimizers.Adam(2e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
        ),
    ]
    print("\n=== Phase 2: fine-tune ===")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_2,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Final unbiased evaluation on held-out 10% test split
    best_model = keras.models.load_model(model_path)
    y_true, y_pred = [], []
    for bx, by in test_ds:
        p = best_model.predict(bx, verbose=0)
        y_true.extend(np.argmax(by.numpy(), axis=1))
        y_pred.extend(np.argmax(p, axis=1))

    short = [c.replace("___", " ")[:30] for c in classes]
    print("\n=== Held-out Test Report (v3) ===")
    print(classification_report(y_true, y_pred, labels=list(range(num_classes)), target_names=short, zero_division=0))

    ok, tot = defaultdict(int), defaultdict(int)
    chilli_to_cotton = 0
    for t, p in zip(y_true, y_pred):
        crop = classes[t].split("___")[0].split(",")[0]
        tot[crop] += 1
        ok[crop] += int(t == p)
        if classes[t].startswith("Chilli___") and classes[p].startswith("Cotton___"):
            chilli_to_cotton += 1
    print("Crop-wise held-out test accuracy:")
    for crop in sorted(tot):
        print(f"  {crop:10s} {ok[crop]/tot[crop]:.2%}  ({tot[crop]} images)")
    print(f"Chilli misclassified as Cotton (test set): {chilli_to_cotton}")
    print(f"\nDone. Best model saved to: {model_path.name}")


if __name__ == "__main__":
    main()
