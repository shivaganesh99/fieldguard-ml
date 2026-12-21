import sys
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image

IMG_SIZE = (224, 224)
THRESHOLD = 0.60
LESS_RELIABLE = {"Cotton___Curl_Virus", "Cotton___Fusarium_Wilt"}

classes = json.load(open("class_names_v2.json"))
advice = json.load(open("recovery_advice.json"))
model = keras.models.load_model("fieldguard_model_v2.keras")

def predict(path):
    img = image.load_img(path, target_size=IMG_SIZE)
    arr = np.expand_dims(image.img_to_array(img), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    return [(classes[i], float(probs[i])) for i in top]

if __name__ == "__main__":
    results = predict(sys.argv[1])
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
        if best in LESS_RELIABLE or best.startswith("Rice___"):
            print("\nCaution: this crop/disease is less reliable in this app. Check the other possibilities and confirm with an expert.")
        print("\nNote: General guidance only. Confirm spray/dose with your local agriculture officer (KVK).")
