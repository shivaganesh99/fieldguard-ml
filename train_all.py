import os
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = "data/color"
CROPS = ("Tomato", "Potato", "Pepper", "Rice", "Chilli", "Cotton")
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS_1 = 4
EPOCHS_2 = 6
UNFREEZE_LAST = 40
AUTOTUNE = -1

classes = sorted(c for c in os.listdir(DATA_DIR) if c.startswith(CROPS))
print("Classes:", len(classes))
json.dump(classes, open("class_names_v2.json", "w"))

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# Class weights, sqrt tho dampen (extreme imbalance ki)
counts = np.array([len(os.listdir(os.path.join(DATA_DIR, c))) for c in classes])
w = np.sqrt(counts.max() / counts)
class_weight = {i: float(x) for i, x in enumerate(w)}

augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(0.2),
])

base = keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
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
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("\n=== Phase 1: head train ===")
if os.path.exists("phase1_v2.keras"):
    print("Phase 1 already done, loading phase1_v2.keras")
    model = keras.models.load_model("phase1_v2.keras")
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
else:
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_1,
              class_weight=class_weight)
    model.save("phase1_v2.keras")
    print("Saved phase1_v2.keras")

# Phase 2
base.trainable = True
for layer in base.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
ckpt = keras.callbacks.ModelCheckpoint(
    "fieldguard_model_v2.keras", monitor="val_accuracy",
    save_best_only=True, verbose=1)
print("\n=== Phase 2: fine-tune ===")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_2,
          class_weight=class_weight, callbacks=[ckpt])
print("Done. Best model: fieldguard_model_v2.keras")
