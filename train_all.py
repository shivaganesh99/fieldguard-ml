import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
CROPS = ("Tomato", "Potato", "Pepper", "Rice", "Chilli", "Cotton")
EXT = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS_1 = 4
EPOCHS_2 = 6
UNFREEZE_LAST = 40
AUTOTUNE = tf.data.AUTOTUNE

classes = sorted(
    d.name for d in DATA_DIR.iterdir()
    if d.is_dir() and d.name.startswith(CROPS)
)
print("Classes:", len(classes))
with (BASE_DIR / "class_names_v2.json").open("w", encoding="utf-8") as f:
    json.dump(classes, f)

# Note: this uses an 80/20 train/val split. For an unbiased final score, evaluate on a
# separate held-out test set (e.g. real_photos/).
train_ds = keras.utils.image_dataset_from_directory(
    str(DATA_DIR), class_names=classes, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH,
).prefetch(AUTOTUNE)
val_ds = keras.utils.image_dataset_from_directory(
    str(DATA_DIR), class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH,
).prefetch(AUTOTUNE)

# Class weights, damped with sqrt (handles extreme imbalance like Cotton vs Tomato)
counts = np.array([
    sum(1 for p in (DATA_DIR / c).iterdir() if p.is_file() and p.suffix.lower() in EXT)
    for c in classes
])
w = np.sqrt(counts.max() / counts)
class_weight = {i: float(x) for i, x in enumerate(w)}

augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(0.2),
])

base = keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = augment(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = keras.Model(inputs, outputs)

# Phase 1
phase1_path = BASE_DIR / "phase1_v2.keras"
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print("\n=== Phase 1: head train ===")
if phase1_path.exists():
    print("Phase 1 already done, loading phase1_v2.keras")
    model = keras.models.load_model(phase1_path)
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
else:
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_1, class_weight=class_weight)
    model.save(phase1_path)
    print("Saved phase1_v2.keras")

# Phase 2
base.trainable = True
for layer in base.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
ckpt = keras.callbacks.ModelCheckpoint(
    str(BASE_DIR / "fieldguard_model_v2.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)
early = keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True,
    verbose=1,
)
print("\n=== Phase 2: fine-tune ===")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_2,
    class_weight=class_weight,
    callbacks=[ckpt, early],
)
print("Done. Best model: fieldguard_model_v2.keras")