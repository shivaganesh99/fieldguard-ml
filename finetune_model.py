import json
from pathlib import Path
import numpy as np
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
EXT = {".jpg", ".jpeg", ".png", ".webp"}
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 8
UNFREEZE_LAST = 40

with (BASE_DIR / "class_names.json").open(encoding="utf-8") as f:
    classes = json.load(f)

train_ds = keras.utils.image_dataset_from_directory(
    str(DATA_DIR), class_names=classes, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH,
)
val_ds = keras.utils.image_dataset_from_directory(
    str(DATA_DIR), class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH,
)

# Class weights (mundu laage)
counts = np.array([
    sum(1 for p in (DATA_DIR / c).iterdir() if p.is_file() and p.suffix.lower() in EXT)
    for c in classes
])
total = counts.sum()
class_weight = {i: float(total / (len(classes) * n)) for i, n in enumerate(counts)}

model = keras.models.load_model(BASE_DIR / "fieldguard_model.keras")

# Base model ni gurthinchi, last layers unfreeze
base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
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

checkpoint = keras.callbacks.ModelCheckpoint(
    str(BASE_DIR / "fieldguard_model_ft.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[checkpoint],
)

print("Done. Best model: fieldguard_model_ft.keras")