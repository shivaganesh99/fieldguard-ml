import os
import json
import numpy as np
from tensorflow import keras

DATA_DIR = "data/color"
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 8
UNFREEZE_LAST = 40

classes = json.load(open("class_names.json"))

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)
val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR, class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH)

# Class weights (mundu laage)
counts = np.array([len(os.listdir(os.path.join(DATA_DIR, c))) for c in classes])
total = counts.sum()
class_weight = {i: total / (len(classes) * n) for i, n in enumerate(counts)}

model = keras.models.load_model("fieldguard_model.keras")

# Base model ni gurthinchi, last layers unfreeze
base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
base.trainable = True
for layer in base.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

checkpoint = keras.callbacks.ModelCheckpoint(
    "fieldguard_model_ft.keras", monitor="val_accuracy",
    save_best_only=True, verbose=1)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
          class_weight=class_weight, callbacks=[checkpoint])

print("Done. Best model: fieldguard_model_ft.keras")
