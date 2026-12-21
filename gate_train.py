import os, json, random
import numpy as np
import joblib
from tensorflow import keras
from tensorflow.keras.preprocessing import image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA_DIR = "data/color"
IMG = (224, 224)
PER = 120
EXT = (".jpg", ".jpeg", ".png")
random.seed(0)

classes = json.load(open("class_names_v2.json"))
supported = set(classes)
others = [d for d in sorted(os.listdir(DATA_DIR))
          if d not in supported and os.path.isdir(os.path.join(DATA_DIR, d))]
print("Unsupported (negative) classes:", len(others))

model = keras.models.load_model("fieldguard_model_v2.keras")
gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
fe = keras.Model(model.input, gap.output)

def files_of(folder, cap=None):
    fs = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(EXT)]
    random.shuffle(fs)
    return fs[:cap] if cap else fs

items = []
for c in classes:
    items += [(f, 1) for f in files_of(os.path.join(DATA_DIR, c), PER)]
for c in others:
    items += [(f, 0) for f in files_of(os.path.join(DATA_DIR, c), PER)]
# nee own "other" photos (mango, brinjal, wheat, soil, hand...) unte add
if os.path.isdir("other_photos"):
    extra = files_of("other_photos")
    print("Extra other_photos:", len(extra))
    items += [(f, 0) for f in extra] * 3

print("Total images:", len(items))
X, y = [], []
batch, labels = [], []
def flush():
    global batch, labels
    if batch:
        X.append(fe.predict(np.stack(batch), verbose=0))
        y.extend(labels)
        batch, labels = [], []
for i, (f, lab) in enumerate(items):
    img = image.load_img(f, target_size=IMG)
    batch.append(image.img_to_array(img)); labels.append(lab)
    if len(batch) == 32:
        flush()
    if i % 500 == 0:
        print(i, "/", len(items))
flush()
X = np.concatenate(X); y = np.array(y)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
clf = LogisticRegression(max_iter=3000, class_weight="balanced")
clf.fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte), target_names=["unsupported", "supported"]))
joblib.dump(clf, "gate.joblib")
print("Saved gate.joblib")
