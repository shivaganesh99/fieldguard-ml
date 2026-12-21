import json
import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

IMG_SIZE = (224, 224)
THRESHOLD = 0.60
LESS_RELIABLE = {"Cotton___Curl_Virus", "Cotton___Fusarium_Wilt"}

UI = {
 "te": {
  "caption": "పంట తెగుళ్ల గుర్తింపు మరియు నివారణ సహాయకుడు. మద్దతు ఉన్న పంటలు: టమాటా, బంగాళదుంప, క్యాప్సికమ్, వరి, మిరప, పత్తి.",
  "tab1": "ఫోటో అప్‌లోడ్", "tab2": "కెమెరా",
  "upload": "ఒక్క ఆకు స్పష్టమైన ఫోటో అప్‌లోడ్ చేయండి",
  "camera": "ఒక్క ఆకు ఫోటో తీయండి",
  "your": "మీ ఫోటో", "result": "ఫలితం", "others": "ఇతర అవకాశాలు",
  "symptoms": "లక్షణాలు", "treatment": "చికిత్స", "prevention": "నివారణ",
  "unsure": "ఖచ్చితంగా చెప్పలేను. దయచేసి ఒక్క ఆకును దగ్గరగా, మంచి వెలుతురులో స్పష్టంగా మళ్లీ ఫోటో తీయండి. మీ పంట మద్దతు ఉన్న జాబితాలో లేకపోతే ఈ యాప్ సహాయం చేయలేదు.",
  "caution": "ఈ పంట/తెగులు ఈ యాప్‌లో తక్కువ నమ్మదగినది. ఇతర అవకాశాలు చూసి, నిపుణులను సంప్రదించండి.",
  "note": "ఇది సాధారణ సూచన మాత్రమే. మందు, మోతాదు కోసం స్థానిక వ్యవసాయ అధికారిని (KVK) సంప్రదించండి."},
 "hi": {
  "caption": "फसल रोग पहचान और उपचार सहायक। समर्थित फसलें: टमाटर, आलू, शिमला मिर्च, धान, मिर्च, कपास।",
  "tab1": "फोटो अपलोड", "tab2": "कैमरा",
  "upload": "एक पत्ती की साफ़ फोटो अपलोड करें",
  "camera": "एक पत्ती की फोटो लें",
  "your": "आपकी फोटो", "result": "नतीजा", "others": "अन्य संभावनाएँ",
  "symptoms": "लक्षण", "treatment": "उपचार", "prevention": "रोकथाम",
  "unsure": "पक्का नहीं कह सकता। कृपया एक पत्ती की पास से, अच्छी रोशनी में साफ़ फोटो दोबारा लें। अगर आपकी फसल समर्थित सूची में नहीं है तो यह ऐप मदद नहीं कर सकता।",
  "caution": "इस ऐप में यह फसल/रोग कम भरोसेमंद है। अन्य संभावनाएँ देखें और विशेषज्ञ से पुष्टि करें।",
  "note": "यह केवल सामान्य सलाह है। दवा और मात्रा के लिए स्थानीय कृषि अधिकारी (KVK) से पूछें।"},
 "en": {
  "caption": "Crop disease and recovery assistant. Supports: Tomato, Potato, Bell Pepper, Rice, Chilli, Cotton.",
  "tab1": "Upload photo", "tab2": "Use camera",
  "upload": "Upload a clear photo of ONE leaf",
  "camera": "Take a photo of one leaf",
  "your": "Your photo", "result": "Result", "others": "Other possibilities",
  "symptoms": "Symptoms", "treatment": "Treatment", "prevention": "Prevention",
  "unsure": "Not sure. Please retake a clear, close photo of one leaf in good light. If your crop is not in the supported list, this app cannot help.",
  "caution": "This crop/disease is less reliable in this app. Check the other possibilities and confirm with an expert.",
  "note": "General guidance only. Confirm spray and dose with your local agriculture officer (KVK)."},
}
UI["pa"] = {
  "caption": "ਫ਼ਸਲ ਦੀਆਂ ਬਿਮਾਰੀਆਂ ਦੀ ਪਛਾਣ ਅਤੇ ਇਲਾਜ ਸਹਾਇਕ। ਸਹਾਇਕ ਫ਼ਸਲਾਂ: ਟਮਾਟਰ, ਆਲੂ, ਸ਼ਿਮਲਾ ਮਿਰਚ, ਝੋਨਾ, ਮਿਰਚ, ਕਪਾਹ (ਨਰਮਾ)।",
  "tab1": "ਫ਼ੋਟੋ ਅੱਪਲੋਡ", "tab2": "ਕੈਮਰਾ",
  "upload": "ਇੱਕ ਪੱਤੇ ਦੀ ਸਾਫ਼ ਫ਼ੋਟੋ ਅੱਪਲੋਡ ਕਰੋ",
  "camera": "ਇੱਕ ਪੱਤੇ ਦੀ ਫ਼ੋਟੋ ਖਿੱਚੋ",
  "your": "ਤੁਹਾਡੀ ਫ਼ੋਟੋ", "result": "ਨਤੀਜਾ", "others": "ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ",
  "symptoms": "ਲੱਛਣ", "treatment": "ਇਲਾਜ", "prevention": "ਰੋਕਥਾਮ",
  "unsure": "ਪੱਕਾ ਨਹੀਂ ਕਹਿ ਸਕਦਾ। ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਪੱਤੇ ਦੀ ਨੇੜਿਓਂ, ਚੰਗੀ ਰੌਸ਼ਨੀ ਵਿੱਚ ਸਾਫ਼ ਫ਼ੋਟੋ ਦੁਬਾਰਾ ਖਿੱਚੋ। ਜੇ ਤੁਹਾਡੀ ਫ਼ਸਲ ਸਹਾਇਕ ਸੂਚੀ ਵਿੱਚ ਨਹੀਂ ਹੈ ਤਾਂ ਇਹ ਐਪ ਮਦਦ ਨਹੀਂ ਕਰ ਸਕਦੀ।",
  "caution": "ਇਸ ਐਪ ਵਿੱਚ ਇਹ ਫ਼ਸਲ/ਬਿਮਾਰੀ ਘੱਟ ਭਰੋਸੇਯੋਗ ਹੈ। ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ ਵੇਖੋ ਅਤੇ ਮਾਹਿਰ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ।",
  "note": "ਇਹ ਸਿਰਫ਼ ਆਮ ਸਲਾਹ ਹੈ। ਦਵਾਈ ਅਤੇ ਮਾਤਰਾ ਲਈ ਸਥਾਨਕ ਖੇਤੀਬਾੜੀ ਅਧਿਕਾਰੀ (KVK) ਨਾਲ ਸਲਾਹ ਕਰੋ।"}
LANGS = {"తెలుగు": "te", "हिन्दी": "hi", "ਪੰਜਾਬੀ": "pa", "English": "en"}

KCC = {
 "te": "సందేహం ఉంటే కిసాన్ కాల్ సెంటర్‌కు ఉచితంగా కాల్ చేయండి: 1800-180-1551 (ఉదయం 6 నుండి రాత్రి 10 వరకు).",
 "hi": "संदेह हो तो किसान कॉल सेंटर पर मुफ़्त कॉल करें: 1800-180-1551 (सुबह 6 से रात 10 बजे तक)।",
 "en": "If in doubt, call the Kisan Call Centre (free): 1800-180-1551 (6 AM to 10 PM).",
}

KCC["pa"] = "ਸ਼ੱਕ ਹੋਵੇ ਤਾਂ ਕਿਸਾਨ ਕਾਲ ਸੈਂਟਰ ਨੂੰ ਮੁਫ਼ਤ ਕਾਲ ਕਰੋ: 1800-180-1551 (ਸਵੇਰੇ 6 ਤੋਂ ਰਾਤ 10 ਵਜੇ ਤੱਕ)।"

st.set_page_config(page_title="AI FieldGuard", page_icon="🌾")

def load_json(path):
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return {}

@st.cache_resource
def load_all():
    model = keras.models.load_model("fieldguard_model_v2.keras")
    classes = json.load(open("class_names_v2.json"))
    advice = {"en": load_json("recovery_advice.json"),
              "te": load_json("recovery_advice_te.json"),
              "hi": load_json("recovery_advice_hi.json"),
              "pa": load_json("recovery_advice_pa.json")}
    return model, classes, advice

model, classes, advice_all = load_all()

choice = st.radio("భాష / भाषा / ਭਾਸ਼ਾ / Language", list(LANGS.keys()), horizontal=True)
lang = LANGS[choice]
T = UI[lang]

def get_advice(cls):
    return advice_all[lang].get(cls) or advice_all["en"][cls]

st.title("🌾 AI FieldGuard")
st.caption(T["caption"])

tab1, tab2 = st.tabs([T["tab1"], T["tab2"]])
with tab1:
    f1 = st.file_uploader(T["upload"], type=["jpg", "jpeg", "png"])
with tab2:
    f2 = st.camera_input(T["camera"])
file = f1 or f2

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption=T["your"], use_container_width=True)

    arr = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    best, conf = classes[top[0]], float(probs[top[0]])

    st.subheader(f"{T['result']}: {get_advice(best)['name']} ({conf:.0%})")
    st.write(T["others"] + ":")
    for i in top[1:]:
        st.write(f"- {get_advice(classes[i])['name']} ({probs[i]:.0%})")

    if conf < THRESHOLD:
        st.warning(T["unsure"])
    else:
        a = get_advice(best)
        st.markdown(f"### {a['name']}")
        st.markdown(f"**{T['symptoms']}:** {a['symptoms']}")
        st.markdown(f"**{T['treatment']}:** {a['treatment']}")
        st.markdown(f"**{T['prevention']}:** {a['prevention']}")
        if best in LESS_RELIABLE or best.startswith("Rice___"):
            st.info(T["caution"])
    st.caption(T["note"])
    st.info(KCC[lang])
