import os, json
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

IMG = (224, 224)
THRESHOLD = 0.60
EXT = (".jpg", ".jpeg", ".png", ".webp")

classes = json.load(open("class_names_v2.json"))
model = keras.models.load_model("fieldguard_model_v2.keras")
gate = None
if os.path.exists("gate.joblib"):
    import joblib
    gate = joblib.load("gate.joblib")
    gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    fe = keras.Model(model.input, gap.output)

stats = {}
for label in sorted(os.listdir("real_photos")):
    folder = os.path.join("real_photos", label)
    if not os.path.isdir(folder):
        continue
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith(EXT):
            continue
        try:
            arr = np.expand_dims(image.img_to_array(image.load_img(os.path.join(folder, f), target_size=IMG)), 0)
        except Exception as e:
            print("skip", f, e); continue
        probs = model.predict(arr, verbose=0)[0]
        top = np.argsort(probs)[::-1][:3]
        best, conf = classes[top[0]], float(probs[top[0]])
        gp = float(gate.predict_proba(fe.predict(arr, verbose=0))[0, 1]) if gate else 1.0
        if gp < 0.5:
            decision = "UNSUPPORTED"
        elif conf < THRESHOLD:
            decision = "UNSURE"
        else:
            decision = best
        ok = (decision == label) if label != "unsupported" else decision in ("UNSUPPORTED", "UNSURE")
        s = stats.setdefault(label, [0, 0])
        s[0] += int(ok); s[1] += 1
        print(f"{'OK ' if ok else 'BAD'} true={label} | pred={decision} ({conf:.0%}) gate={gp:.2f} | top3=" +
              ", ".join(f"{classes[i]} {probs[i]:.0%}" for i in top) + f" | {f}")

print("\n=== Summary ===")
tot_ok = tot = 0
for k, (a, b) in stats.items():
    print(f"{k}: {a}/{b}")
    tot_ok += a; tot += b
if tot:
    print(f"Overall: {tot_ok}/{tot} = {tot_ok/tot:.0%}")
else:
    print("No photos found in real_photos/ yet.")
