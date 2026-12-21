import sys
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

IMG_SIZE = (224, 224)
THRESHOLD = 0.60

classes = json.load(open("class_names.json"))
advice = json.load(open("recovery_advice.json"))
model = keras.models.load_model("fieldguard_model_ft.keras")

def predict(path):
    img = image.load_img(path, target_size=IMG_SIZE)
    arr = np.expand_dims(image.img_to_array(img), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    return [(classes[i], float(probs[i])) for i in top]

if __name__ == "__main__":
    path = sys.argv[1]
    results = predict(path)
    best, conf = results[0]
    print(f"\nTop prediction: {best} ({conf:.0%})")
    print("Other possibilities:", ", ".join(f"{c} ({p:.0%})" for c, p in results[1:]))
    if conf < THRESHOLD:
        print("\nNot sure. Please retake a clear, close photo of one leaf in good light.")
    else:
        a = advice[best]
        print(f"\n{a['name']}")
        print("Symptoms  :", a["symptoms"])
        print("Treatment :", a["treatment"])
        print("Prevention:", a["prevention"])
        print("\nNote: General guidance only. Confirm spray/dose with your local agriculture officer (KVK).")
