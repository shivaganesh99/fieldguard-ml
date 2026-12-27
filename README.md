# AI FieldGuard

Multilingual crop leaf disease detection and recovery assistant built with TensorFlow/Keras (MobileNetV2) and Streamlit.

## Supported Crops (31 classes)
- Tomato
- Potato
- Bell Pepper
- Rice
- Chilli
- Cotton *(note: `Cotton___Curl_Virus` and `Cotton___Fusarium_Wilt` have very few training images and are marked less reliable)*

Supported UI & advice languages: **Telugu (తెలుగు)**, **Hindi (हिन्दी)**, **Punjabi (ਪੰਜਾਬੀ)**, **English**.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For training, evaluation, gate training, and TFLite export:

```bash
pip install -r requirements-dev.txt
```

## Run the Web App

```bash
streamlit run app.py
```

The app uses `fieldguard_model_v3.keras`, `class_names_v3.json`, `gate.json` (unsupported-leaf filter), and `recovery_advice*.json`.

## Scripts

- `predict_v2.py <image_path>` — CLI prediction with gate check (uses v3 model)
- `real_test.py` — Evaluate on field photos under `real_photos/<class_name>/` (and `real_photos/unsupported/`)
- `train_v3.py` — Train v3 model (31 classes, outdoor background augmentation on white cutouts, capped class weights, 80/10/10 split)
- `train_all.py` — Legacy v2 trainer (31 classes, MobileNetV2 two-phase fine-tuning)
- `evaluate_v2.py` — Validation metrics and confusion matrix (`confusion_matrix_v2.png`)
- `gate_train.py` — Train unsupported-leaf gate and save both `gate.joblib` and `gate.json` (syncs to `app_assets/`)
- `convert_tflite.py` — Export `fieldguard.tflite` (FP16), verify against Keras, and populate `app_assets/`
- `tflite_check.py` — Compare dynamic vs FP16 TFLite variants on validation images

Legacy v1 scripts (15 classes): `explore_data.py`, `train_model.py`, `finetune_model.py`, `evaluate_model.py`, `predict.py`.

## Notes
- Guidance is general only. Confirm sprays and dosages with your local agriculture officer (KVK) or call the Kisan Call Centre: **1800-180-1551**.
- `real_photos/` currently has very few real-world field images; add diverse photos per class before trusting field accuracy.
- `gate_train.py` uses `data/color` (PlantVillage lab images) as negatives; add real-world non-crop/background photos in `other_photos/` to strengthen field rejection.
