import json
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras
BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)
THRESHOLD = 0.60
GATE_THRESHOLD = 0.50
LESS_RELIABLE = {"Cotton___Curl_Virus", "Cotton___Fusarium_Wilt"}
HIGH_RISK = {
    "Potato___Late_blight",
    "Tomato___Late_blight",
    "Rice___Leaf_Blast",
    "Rice___Bacterial_Leaf_Blight",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Chilli___Curl_Virus",
    "Cotton___Curl_Virus",
    "Cotton___Fusarium_Wilt",
}
UI = {
 "te": {
  "caption": "పంట తెగుళ్ల గుర్తింపు మరియు నివారణ సహాయకుడు. మద్దతు ఉన్న పంటలు: టమాటా, బంగాళదుంప, క్యాప్సికమ్, వరి, మిరప, పత్తి.",
  "tab1": "ఫోటో అప్‌లోడ్", "tab2": "కెమెరా",
  "upload": "ఒక్క ఆకు స్పష్టమైన ఫోటో అప్‌లోడ్ చేయండి",
  "camera": "ఒక్క ఆకు ఫోటో తీయండి",
  "your": "మీ ఫోటో", "result": "ఫలితం", "others": "ఇతర అవకాశాలు",
  "symptoms": "లక్షణాలు", "treatment": "చికిత్స", "prevention": "నివారణ",
  "unsupported": "ఈ ఫోటో మద్దతు ఉన్న పంట ఆకు లాగా కనిపించడం లేదు. దయచేసి టమాటా, బంగాళదుంప, క్యాప్సికమ్, వరి, మిరప, లేదా పత్తి ఆకు స్పష్టమైన ఫోటోను అప్‌లోడ్ చేయండి.",
  "unsure": "ఖచ్చితంగా చెప్పలేను. దయచేసి ఒక్క ఆకును దగ్గరగా, మంచి వెలుతురులో స్పష్టంగా మళ్లీ ఫోటో తీయండి. మీ పంట మద్దతు ఉన్న జాబితాలో లేకపోతే ఈ యాప్ సహాయం చేయలేదు.",
  "caution": "ఈ పంట/తెగులు ఈ యాప్‌లో తక్కువ నమ్మదగినది. ఇతర అవకాశాలు చూసి, నిపుణులను సంప్రదించండి.",
  "invalid_img": "ఈ ఫోటోను చదవలేకపోయాము. దయచేసి వేరే JPG/PNG/WEBP ఫోటోను ప్రయత్నించండి.",
  "conf": "నమ్మకం",
  "risk_low": "🟢 ఆరోగ్యంగా ఉంది",
  "risk_med": "🟡 మధ్యస్థ ప్రమాదం • గమనించి చికిత్స చేయండి",
  "risk_high": "🔴 అధిక ప్రమాదం • వెంటనే చర్య తీసుకోండి",
  "note": "ఇది సాధారణ సూచన మాత్రమే. మందు, మోతాదు కోసం స్థానిక వ్యవసాయ అధికారిని (KVK) సంప్రదించండి."},
 "hi": {
  "caption": "फसल रोग पहचान और उपचार सहायक। समर्थित फसलें: टमाटर, आलू, शिमला मिर्च, धान, मिर्च, कपास।",
  "tab1": "फोटो अपलोड", "tab2": "कैमरा",
  "upload": "एक पत्ती की साफ़ फोटो अपलोड करें",
  "camera": "एक पत्ती की फोटो लें",
  "your": "आपकी फोटो", "result": "नतीजा", "others": "अन्य संभावनाएँ",
  "symptoms": "लक्षण", "treatment": "उपचार", "prevention": "रोकथाम",
  "unsupported": "यह फोटो किसी समर्थित फसल की पत्ती जैसी नहीं लग रही। कृपया टमाटर, आलू, शिमला मिर्च, धान, मिर्च या कपास की एक साफ़ पत्ती की फोटो अपलोड करें।",
  "unsure": "पक्का नहीं कह सकता। कृपया एक पत्ती की पास से, अच्छी रोशनी में साफ़ फोटो दोबारा लें। अगर आपकी फसल समर्थित सूची में नहीं है तो यह ऐप मदद नहीं कर सकता।",
  "caution": "इस ऐप में यह फसल/रोग कम भरोसेमंद है। अन्य संभावनाएँ देखें और विशेषज्ञ से पुष्टि करें।",
  "invalid_img": "यह फोटो पढ़ी नहीं जा सकी। कृपया कोई दूसरी JPG/PNG/WEBP फोटो आज़माएँ।",
  "conf": "विश्वास",
  "risk_low": "🟢 स्वस्थ फसल",
  "risk_med": "🟡 मध्यम जोखिम • निगरानी और उपचार करें",
  "risk_high": "🔴 उच्च जोखिम • तुरंत कार्रवाई करें",
  "note": "यह केवल सामान्य सलाह है। दवा और मात्रा के लिए स्थानीय कृषि अधिकारी (KVK) से पूछें।"},
 "pa": {
  "caption": "ਫ਼ਸਲ ਦੀਆਂ ਬਿਮਾਰੀਆਂ ਦੀ ਪਛਾਣ ਅਤੇ ਇਲਾਜ ਸਹਾਇਕ। ਸਹਾਇਕ ਫ਼ਸਲਾਂ: ਟਮਾਟਰ, ਆਲੂ, ਸ਼ਿਮਲਾ ਮਿਰਚ, ਝੋਨਾ, ਮਿਰਚ, ਕਪਾਹ (ਨਰਮਾ)।",
  "tab1": "ਫ਼ੋਟੋ ਅੱਪਲੋਡ", "tab2": "ਕੈਮਰਾ",
  "upload": "ਇੱਕ ਪੱਤੇ ਦੀ ਸਾਫ਼ ਫ਼ੋਟੋ ਅੱਪਲੋਡ ਕਰੋ",
  "camera": "ਇੱਕ ਪੱਤੇ ਦੀ ਫ਼ੋਟੋ ਖਿੱਚੋ",
  "your": "ਤੁਹਾਡੀ ਫ਼ੋਟੋ", "result": "ਨਤੀਜਾ", "others": "ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ",
  "symptoms": "ਲੱਛਣ", "treatment": "ਇਲਾਜ", "prevention": "ਰੋਕਥਾਮ",
  "unsupported": "ਇਹ ਫ਼ੋਟੋ ਕਿਸੇ ਸਹਾਇਕ ਫ਼ਸਲ ਦੇ ਪੱਤੇ ਵਰਗੀ ਨਹੀਂ ਲੱਗ ਰਹੀ। ਕਿਰਪਾ ਕਰਕੇ ਟਮਾਟਰ, ਆਲੂ, ਸ਼ਿਮਲਾ ਮਿਰਚ, ਝੋਨਾ, ਮਿਰਚ ਜਾਂ ਕਪਾਹ ਦੇ ਇੱਕ ਸਾਫ਼ ਪੱਤੇ ਦੀ ਫ਼ੋਟੋ ਅੱਪਲੋਡ ਕਰੋ।",
  "unsure": "ਪੱਕਾ ਨਹੀਂ ਕਹਿ ਸਕਦਾ। ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਪੱਤੇ ਦੀ ਨੇੜਿਓਂ, ਚੰਗੀ ਰੌਸ਼ਨੀ ਵਿੱਚ ਸਾਫ਼ ਫ਼ੋਟੋ ਦੁਬਾਰਾ ਖਿੱਚੋ। ਜੇ ਤੁਹਾਡੀ ਫ਼ਸਲ ਸਹਾਇਕ ਸੂਚੀ ਵਿੱਚ ਨਹੀਂ ਹੈ ਤਾਂ ਇਹ ਐਪ ਮਦਦ ਨਹੀਂ ਕਰ ਸਕਦੀ।",
  "caution": "ਇਸ ਐਪ ਵਿੱਚ ਇਹ ਫ਼ਸਲ/ਬਿਮਾਰੀ ਘੱਟ ਭਰੋਸੇਯੋਗ ਹੈ। ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ ਵੇਖੋ ਅਤੇ ਮਾਹਿਰ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ।",
  "invalid_img": "ਇਹ ਫ਼ੋਟੋ ਪੜ੍ਹੀ ਨਹੀਂ ਜਾ ਸਕੀ। ਕਿਰਪਾ ਕਰਕੇ ਕੋਈ ਹੋਰ JPG/PNG/WEBP ਫ਼ੋਟੋ ਵਰਤੋ।",
  "conf": "ਭਰੋਸਾ",
  "risk_low": "🟢 ਸਿਹਤਮੰਦ ਫ਼ਸਲ",
  "risk_med": "🟡 ਦਰਮਿਆਨਾ ਖ਼ਤਰਾ • ਨਿਗਰਾਨੀ ਅਤੇ ਇਲਾਜ ਕਰੋ",
  "risk_high": "🔴 ਵੱਡਾ ਖ਼ਤਰਾ • ਤੁਰੰਤ ਕਾਰਵਾਈ ਕਰੋ",
  "note": "ਇਹ ਸਿਰਫ਼ ਆਮ ਸਲਾਹ ਹੈ। ਦਵਾਈ ਅਤੇ ਮਾਤਰਾ ਲਈ ਸਥਾਨਕ ਖੇਤੀਬਾੜੀ ਅਧਿਕਾਰੀ (KVK) ਨਾਲ ਸਲਾਹ ਕਰੋ।"},
 "en": {
  "caption": "Crop disease and recovery assistant. Supports: Tomato, Potato, Bell Pepper, Rice, Chilli, Cotton.",
  "tab1": "Upload photo", "tab2": "Use camera",
  "upload": "Upload a clear photo of ONE leaf",
  "camera": "Take a photo of one leaf",
  "your": "Your photo", "result": "Result", "others": "Other possibilities",
  "symptoms": "Symptoms", "treatment": "Treatment", "prevention": "Prevention",
  "unsupported": "This photo does not look like a supported crop leaf. Please upload a clear photo of a Tomato, Potato, Bell Pepper, Rice, Chilli, or Cotton leaf.",
  "unsure": "Not sure. Please retake a clear, close photo of one leaf in good light. If your crop is not in the supported list, this app cannot help.",
  "caution": "This crop/disease is less reliable in this app. Check the other possibilities and confirm with an expert.",
  "invalid_img": "Could not read this image. Please try another JPG, PNG, or WEBP photo.",
  "conf": "Confidence",
  "risk_low": "🟢 Healthy • No disease",
  "risk_med": "🟡 Medium risk • Monitor & treat",
  "risk_high": "🔴 High risk • Act quickly",
  "note": "General guidance only. Confirm spray and dose with your local agriculture officer (KVK)."},
}
LANGS = {"తెలుగు": "te", "हिन्दी": "hi", "ਪੰਜਾਬੀ": "pa", "English": "en"}
KCC = {
 "te": "సందేహం ఉంటే కిసాన్ కాల్ సెంటర్‌కు ఉచితంగా కాల్ చేయండి: 1800-180-1551 (ఉదయం 6 నుండి రాత్రి 10 వరకు).",
 "hi": "संदेह हो तो किसान कॉल सेंटर पर मुफ़्त कॉल करें: 1800-180-1551 (सुबह 6 से रात 10 बजे तक)।",
 "pa": "ਸ਼ੱਕ ਹੋਵੇ ਤਾਂ ਕਿਸਾਨ ਕਾਲ ਸੈਂਟਰ ਨੂੰ ਮੁਫ਼ਤ ਕਾਲ ਕਰੋ: 1800-180-1551 (ਸਵੇਰੇ 6 ਤੋਂ ਰਾਤ 10 ਵਜੇ ਤੱਕ)।",
 "en": "If in doubt, call the Kisan Call Centre (free): 1800-180-1551 (6 AM to 10 PM).",
}
st.set_page_config(page_title="AI FieldGuard", page_icon="🌾")
def load_json(path: Path, default=None):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return {} if default is None else default
@st.cache_resource
def load_all():
    model_path = BASE_DIR / "fieldguard_model_v3.keras"
    classes_path = BASE_DIR / "class_names_v3.json"
    if not model_path.exists() or not classes_path.exists():
        raise FileNotFoundError(
            "Required model files missing (fieldguard_model_v3.keras / class_names_v3.json)."
        )
    model = keras.models.load_model(model_path)
    classes = load_json(classes_path, default=[])
    advice = {
        "en": load_json(BASE_DIR / "recovery_advice.json"),
        "te": load_json(BASE_DIR / "recovery_advice_te.json"),
        "hi": load_json(BASE_DIR / "recovery_advice_hi.json"),
        "pa": load_json(BASE_DIR / "recovery_advice_pa.json"),
    }
    gate_data = load_json(BASE_DIR / "gate.json", default=None)
    gate = None
    multi_model = model
    if gate_data and "coef" in gate_data and "intercept" in gate_data:
        gap = next(
            (l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D)),
            None,
        )
        if gap is not None:
            multi_model = keras.Model(model.input, [model.output, gap.output])
            gate = {
                "coef": np.asarray(gate_data["coef"], dtype=np.float32),
                "intercept": float(gate_data["intercept"]),
            }
    return multi_model, classes, advice, gate
def gate_score(features: np.ndarray, gate: dict) -> float:
    z = float(np.dot(features, gate["coef"]) + gate["intercept"])
    z = float(np.clip(z, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(-z)))
def pick_active_file(f1, f2):
    id1 = getattr(f1, "file_id", None)
    id2 = getattr(f2, "file_id", None)
    prev1 = st.session_state.get("_f1_id")
    prev2 = st.session_state.get("_f2_id")
    if id1 != prev1 and f1 is not None:
        st.session_state["_active_src"] = "upload"
    elif id2 != prev2 and f2 is not None:
        st.session_state["_active_src"] = "camera"
    st.session_state["_f1_id"] = id1
    st.session_state["_f2_id"] = id2
    src = st.session_state.get("_active_src")
    if src == "camera" and f2 is not None:
        return f2
    if src == "upload" and f1 is not None:
        return f1
    return f2 if f2 is not None else f1
try:
    multi_model, classes, advice_all, gate = load_all()
except Exception as e:
    st.error(f"Startup error: {e}")
    st.stop()
choice = st.radio("భాష / भाषा / ਭਾਸ਼ਾ / Language", list(LANGS.keys()), horizontal=True)
lang = LANGS[choice]
T = UI[lang]
def get_advice(cls: str) -> dict:
    fallback = {
        "name": cls.replace("___", " - ").replace("_", " "),
        "symptoms": "N/A",
        "treatment": "Consult your local agriculture officer (KVK).",
        "prevention": "N/A",
    }
    return advice_all[lang].get(cls) or advice_all["en"].get(cls) or fallback
st.title("🌾 AI FieldGuard")
st.caption(T["caption"])
tab1, tab2 = st.tabs([T["tab1"], T["tab2"]])
with tab1:
    f1 = st.file_uploader(T["upload"], type=["jpg", "jpeg", "png", "webp"])
with tab2:
    f2 = st.camera_input(T["camera"])
file = pick_active_file(f1, f2)
if file is not None:
    try:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception:
        st.error(T["invalid_img"])
        st.stop()
    st.image(img, caption=T["your"], use_container_width=True)
    arr = np.expand_dims(np.asarray(img.resize(IMG_SIZE), dtype=np.float32), 0)
    if gate is not None:
        probs_batch, feats_batch = multi_model.predict(arr, verbose=0)
        probs = probs_batch[0]
        g_prob = gate_score(feats_batch[0], gate)
    else:
        probs = multi_model.predict(arr, verbose=0)[0]
        g_prob = 1.0
    top = np.argsort(probs)[::-1][:3]
    best, conf = classes[top[0]], float(probs[top[0]])
    if g_prob < GATE_THRESHOLD:
        st.warning(T["unsupported"])
        with st.expander(T["others"]):
            for i in top:
                st.write(f"- {get_advice(classes[i])['name']} ({probs[i]:.0%})")
    elif conf < THRESHOLD:
        st.warning(T["unsure"])
        with st.expander(T["others"]):
            for i in top:
                st.write(f"- {get_advice(classes[i])['name']} ({probs[i]:.0%})")
    else:
        a = get_advice(best)
        if "healthy" in best.lower():
            st.success(T["risk_low"])
        elif best in HIGH_RISK:
            st.error(T["risk_high"])
        else:
            st.warning(T["risk_med"])
        st.subheader(f"{T['result']}: {a['name']}")
        st.caption(f"{T['conf']}: {conf:.0%}")
        st.progress(min(max(conf, 0.0), 1.0))
        st.write(T["others"] + ":")
        for i in top[1:]:
            st.write(f"- {get_advice(classes[i])['name']} ({probs[i]:.0%})")
        st.markdown(f"**{T['symptoms']}:** {a['symptoms']}")
        st.markdown(f"**{T['treatment']}:** {a['treatment']}")
        st.markdown(f"**{T['prevention']}:** {a['prevention']}")
        if best in LESS_RELIABLE or best.startswith("Rice___"):
            st.info(T["caution"])
    st.caption(T["note"])
    st.info(KCC[lang])