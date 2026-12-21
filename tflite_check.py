import os, json, random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image

random.seed(1)
DATA = "data/color"
classes = json.load(open("class_names_v2.json"))
model = keras.models.load_model("fieldguard_model_v2.keras")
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
    open(f"fieldguard_{k}.tflite", "wb").write(blob)
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    variants[k] = it
    print(k, f"{len(blob)/1e6:.1f} MB")

def run(it, x):
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    for d in it.get_output_details():
        if d["shape"][-1] == len(classes):
            return it.get_tensor(d["index"])[0]

samples = []
for ci, c in enumerate(classes):
    fs = [f for f in os.listdir(os.path.join(DATA, c)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    for f in random.sample(fs, min(10, len(fs))):
        samples.append((os.path.join(DATA, c, f), ci))
print("Images:", len(samples))

res = {"keras": [0, 0]}
diffs = {k: [] for k in variants}
agree = {k: 0 for k in variants}
correct = {k: 0 for k in variants}
flip = {k: 0 for k in variants}   # 0.60 threshold ki oka vaipu, inkoka vaipu
kc = 0
for p, lab in samples:
    x = np.expand_dims(image.img_to_array(image.load_img(p, target_size=(224, 224))), 0).astype("float32")
    kp = model.predict(x, verbose=0)[0]
    kc += int(kp.argmax() == lab)
    for k, it in variants.items():
        tp = run(it, x)
        agree[k] += int(tp.argmax() == kp.argmax())
        correct[k] += int(tp.argmax() == lab)
        diffs[k].append(abs(float(tp.max()) - float(kp.max())))
        flip[k] += int((tp.max() >= 0.6) != (kp.max() >= 0.6))

n = len(samples)
print(f"\nKeras correct: {kc}/{n}")
for k in variants:
    print(f"{k}: same top-class as Keras {agree[k]}/{n} | correct {correct[k]}/{n} | "
          f"mean confidence diff {np.mean(diffs[k]):.3f} | threshold flips {flip[k]}")
