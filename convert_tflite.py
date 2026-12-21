import json, os, shutil
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image

model = keras.models.load_model("fieldguard_model_v2.keras")
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
multi = keras.Model(model.input, [model.output, gap.output])

conv = tf.lite.TFLiteConverter.from_keras_model(multi)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
tfl = conv.convert()
open("fieldguard.tflite", "wb").write(tfl)
print(f"Saved fieldguard.tflite ({len(tfl)/1e6:.1f} MB)")

# Check: Keras vs TFLite same answer ichindo
folder = "data/color/Chilli___Curl_Virus"
f = os.path.join(folder, sorted(os.listdir(folder))[0])
x = np.expand_dims(image.img_to_array(image.load_img(f, target_size=(224, 224))), 0).astype("float32")
kp = model.predict(x, verbose=0)[0]

it = tf.lite.Interpreter(model_content=tfl)
it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], x)
it.invoke()
tp = None
for d in it.get_output_details():
    if d["shape"][-1] == kp.shape[0]:
        tp = it.get_tensor(d["index"])[0]
print("Keras top:", int(kp.argmax()), "TFLite top:", int(tp.argmax()),
      "| max diff:", float(np.abs(kp - tp).max()))

# Gate weights (unte)
if os.path.exists("gate.joblib"):
    import joblib
    g = joblib.load("gate.joblib")
    json.dump({"coef": g.coef_[0].tolist(), "intercept": float(g.intercept_[0])},
              open("gate.json", "w"))
    print("Saved gate.json")

# App ki kavalsina files oke folder lo
os.makedirs("app_assets", exist_ok=True)
for fn in ["fieldguard.tflite", "class_names_v2.json", "recovery_advice.json",
           "recovery_advice_te.json", "recovery_advice_hi.json",
           "recovery_advice_pa.json", "gate.json"]:
    if os.path.exists(fn):
        shutil.copy(fn, "app_assets/" + fn)
print("Copied to app_assets:", sorted(os.listdir("app_assets")))
