import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = "data/color"
CROPS = ("Tomato", "Potato", "Pepper")
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 5

classes = sorted(c for c in os.listdir(DATA_DIR) if c.startswith(CROPS))
print("Classes:", len(classes))

# Class names save (later app lo kavali)
with open("class_names.json", "w") as f:
    json.dump(classes, f)

# 1. Data load (80% train, 20% validation)
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)

# 2. Class weights (imbalance fix)
counts = np.array([len(os.listdir(os.path.join(DATA_DIR, c))) for c in classes])
total = counts.sum()
class_weight = {i: total / (len(classes) * n) for i, n in enumerate(counts)}

# 3. Augmentation
augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomBrightness(0.2),
])

# 4. Model: MobileNetV2 + mana layers
base = keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False  # mundu base ni freeze chestham

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = augment(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# 5. Train
model.fit(train_ds, validation_data=val_ds,
          epochs=EPOCHS, class_weight=class_weight)

# 6. Save
model.save("fieldguard_model.keras")
print("Model saved: fieldguard_model.keras")
