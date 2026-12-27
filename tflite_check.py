import json
import random
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "color"
IMG_SIZE = (224, 224)
BATCH = 32
MAX_SAMPLES = 300
random.seed(1)

with (BASE_DIR / "class_names_v2.json").open(encoding="utf-8") as f:
    classes = json.load(f)

model = keras.models.load_model(BASE_DIR / "fieldguard_model_v2.keras")
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
multi = keras.Model(model.input, [model.output, gap.output])


def convert(kind):
    c = tf.lite.TFLiteConverter.from_keras_model(multi)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind == "fp16":
        c.target_spec.supported_types = [tf.float16]
    return c.convert()


variants = {}
for k in ["dynamic", "fp16"]:
    blob = convert(k)
    (BASE_DIR / f"fieldguard_{k}.tflite").write_bytes(blob)
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    in_idx = it.get_input_details()[0]["index"]
    out_idx = next(
        d["index"] for d in it.get_output_details() if d["shape"][-1] == len(classes)
    )
    variants[k] = (it, in_idx, out_idx)
    print(k, f"{len(blob)/1e6:.1f} MB")


def run(entry, x):
    it, in_idx, out_idx = entry
    it.set_tensor(in_idx, x)
    it.invoke()
    return it.get_tensor(out_idx)[0]


# Use the validation split (matching train_all.py seed/split) so results aren't mixed with train data
val_ds = keras.utils.image_dataset_from_directory(
    str(DATA_DIR), class_names=classes, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH,
)
samples = []
for bx, by in val_ds:
    for i in range(bx.shape[0]):
        samples.append((bx[i].numpy().astype(np.float32), int(by[i].numpy())))
        if len(samples) >= MAX_SAMPLES:
            break
    if len(samples) >= MAX_SAMPLES:
        break
print("Validation images tested:", len(samples))

diffs = {k: [] for k in variants}
agree = {k: 0 for k in variants}
correct = {k: 0 for k in variants}
flip = {k: 0 for k in variants}
kc = 0

for img, lab in samples:
    x = np.expand_dims(img, 0)
    kp = model.predict(x, verbose=0)[0]
    kc += int(kp.argmax() == lab)
    for k, entry in variants.items():
        tp = run(entry, x)
        agree[k] += int(tp.argmax() == kp.argmax())
        correct[k] += int(tp.argmax() == lab)
        diffs[k].append(abs(float(tp.max()) - float(kp.max())))
        flip[k] += int((tp.max() >= 0.6) != (kp.max() >= 0.6))

n = len(samples)
print(f"\nKeras correct: {kc}/{n}")
for k in variants:
    print(
        f"{k}: same top-class as Keras {agree[k]}/{n} | correct {correct[k]}/{n} | "
        f"mean confidence diff {np.mean(diffs[k]):.3f} | threshold flips {flip[k]}"
    )