class AppStrings {
  final String code;
  final String label;
  final String subtitle;
  final String offlineBadge;
  final String camera;
  final String gallery;
  final String analyzing;
  final String result;
  final String others;
  final String symptoms;
  final String treatment;
  final String prevention;
  final String unsupported;
  final String unsure;
  final String caution;
  final String invalidImg;
  final String note;
  final String kccText;
  final String callKcc;
  final String confidence;
  final String riskLow;
  final String riskMedium;
  final String riskHigh;
  final String emptyHint;

  const AppStrings({
    required this.code,
    required this.label,
    required this.subtitle,
    required this.offlineBadge,
    required this.camera,
    required this.gallery,
    required this.analyzing,
    required this.result,
    required this.others,
    required this.symptoms,
    required this.treatment,
    required this.prevention,
    required this.unsupported,
    required this.unsure,
    required this.caution,
    required this.invalidImg,
    required this.note,
    required this.kccText,
    required this.callKcc,
    required this.confidence,
    required this.riskLow,
    required this.riskMedium,
    required this.riskHigh,
    required this.emptyHint,
  });
}

const kSupportedLanguages = <AppStrings>[
  AppStrings(
    code: 'te',
    label: 'తెలుగు',
    subtitle:
        'టమాటా, బంగాళదుంప, క్యాప్సికమ్, వరి, మిరప, పత్తి తెగుళ్ల గుర్తింపు మరియు నివారణ.',
    offlineBadge: 'ఆఫ్‌లైన్ మోడ్ • ఇంటర్నెట్ అవసరం లేదు',
    camera: 'కెమెరా',
    gallery: 'గ్యాలరీ',
    analyzing: 'ఆకును పరిశీలిస్తున్నాము...',
    result: 'ఫలితం',
    others: 'ఇతర అవకాశాలు',
    symptoms: 'లక్షణాలు',
    treatment: 'చికిత్స',
    prevention: 'నివారణ',
    unsupported:
        'ఈ ఫోటో మద్దతు ఉన్న పంట ఆకు లాగా కనిపించడం లేదు. దయచేసి టమాటా, బంగాళదుంప, క్యాప్సికమ్, వరి, మిరప, లేదా పత్తి ఆకు స్పష్టమైన ఫోటోను తీసుకోండి.',
    unsure:
        'ఖచ్చితంగా చెప్పలేను. దయచేసి ఒక్క ఆకును దగ్గరగా, మంచి వెలుతురులో స్పష్టంగా మళ్లీ ఫోటో తీయండి.',
    caution:
        'ఈ పంట/తెగులు ఈ యాప్‌లో తక్కువ నమ్మదగినది. ఇతర అవకాశాలు చూసి, నిపుణులను సంప్రదించండి.',
    invalidImg:
        'ఈ ఫోటోను చదవలేకపోయాము. దయచేసి వేరే JPG/PNG/WEBP ఫోటోను ప్రయత్నించండి.',
    note:
        'ఇది సాధారణ సూచన మాత్రమే. మందు, మోతాదు కోసం స్థానిక వ్యవసాయ అధికారిని (KVK) సంప్రదించండి.',
    kccText:
        'సందేహం ఉంటే కిసాన్ కాల్ సెంటర్‌కు ఉచితంగా కాల్ చేయండి: 1800-180-1551 (ఉదయం 6 – రాత్రి 10).',
    callKcc: 'కిసాన్ కాల్ సెంటర్',
    confidence: 'నమ్మకం',
    riskLow: 'ఆరోగ్యంగా ఉంది',
    riskMedium: 'మధ్యస్థ ప్రమాదం • గమనించి చికిత్స చేయండి',
    riskHigh: 'అధిక ప్రమాదం • వెంటనే చర్య తీసుకోండి',
    emptyHint: 'ఒక్క ఆకు స్పష్టమైన ఫోటోను తీయండి లేదా గ్యాలరీ నుండి ఎంచుకోండి.',
  ),
  AppStrings(
    code: 'hi',
    label: 'हिन्दी',
    subtitle:
        'टमाटर, आलू, शिमला मिर्च, धान, मिर्च, कपास रोग पहचान और उपचार सहायक।',
    offlineBadge: 'ऑफ़लाइन मोड • इंटरनेट की ज़रूरत नहीं',
    camera: 'कैमरा',
    gallery: 'गैलरी',
    analyzing: 'पत्ती की जाँच हो रही है...',
    result: 'नतीजा',
    others: 'अन्य संभावनाएँ',
    symptoms: 'लक्षण',
    treatment: 'उपचार',
    prevention: 'रोकथाम',
    unsupported:
        'यह फोटो किसी समर्थित फसल की पत्ती जैसी नहीं लग रही। कृपया टमाटर, आलू, शिमला मिर्च, धान, मिर्च या कपास की एक साफ़ पत्ती की फोटो लें।',
    unsure:
        'पक्का नहीं कह सकता। कृपया एक पत्ती की पास से, अच्छी रोशनी में साफ़ फोटो दोबारा लें।',
    caution:
        'इस ऐप में यह फसल/रोग कम भरोसेमंद है। अन्य संभावनाएँ देखें और विशेषज्ञ से पुष्टि करें।',
    invalidImg:
        'यह फोटो पढ़ी नहीं जा सकी। कृपया कोई दूसरी JPG/PNG/WEBP फोटो आज़माएँ।',
    note:
        'यह केवल सामान्य सलाह है। दवा और मात्रा के लिए स्थानीय कृषि अधिकारी (KVK) से पूछें।',
    kccText:
        'संदेह हो तो किसान कॉल सेंटर पर मुफ़्त कॉल करें: 1800-180-1551 (सुबह 6 – रात 10)।',
    callKcc: 'किसान कॉल सेंटर',
    confidence: 'विश्वास',
    riskLow: 'स्वस्थ फसल',
    riskMedium: 'मध्यम जोखिम • निगरानी और उपचार करें',
    riskHigh: 'उच्च जोखिम • तुरंत कार्रवाई करें',
    emptyHint: 'एक पत्ती की साफ़ फोटो लें या गैलरी से चुनें।',
  ),
  AppStrings(
    code: 'pa',
    label: 'ਪੰਜਾਬੀ',
    subtitle:
        'ਟਮਾਟਰ, ਆਲੂ, ਸ਼ਿਮਲਾ ਮਿਰਚ, ਝੋਨਾ, ਮਿਰਚ, ਕਪਾਹ ਦੀਆਂ ਬਿਮਾਰੀਆਂ ਦੀ ਪਛਾਣ ਅਤੇ ਇਲਾਜ।',
    offlineBadge: 'ਆਫ਼ਲਾਈਨ ਮੋਡ • ਇੰਟਰਨੈੱਟ ਦੀ ਲੋੜ ਨਹੀਂ',
    camera: 'ਕੈਮਰਾ',
    gallery: 'ਗੈਲਰੀ',
    analyzing: 'ਪੱਤੇ ਦੀ ਜਾਂਚ ਹੋ ਰਹੀ ਹੈ...',
    result: 'ਨਤੀਜਾ',
    others: 'ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ',
    symptoms: 'ਲੱਛਣ',
    treatment: 'ਇਲਾਜ',
    prevention: 'ਰੋਕਥਾਮ',
    unsupported:
        'ਇਹ ਫ਼ੋਟੋ ਕਿਸੇ ਸਹਾਇਕ ਫ਼ਸਲ ਦੇ ਪੱਤੇ ਵਰਗੀ ਨਹੀਂ ਲੱਗ ਰਹੀ। ਕਿਰਪਾ ਕਰਕੇ ਟਮਾਟਰ, ਆਲੂ, ਸ਼ਿਮਲਾ ਮਿਰਚ, ਝੋਨਾ, ਮਿਰਚ ਜਾਂ ਕਪਾਹ ਦੇ ਇੱਕ ਸਾਫ਼ ਪੱਤੇ ਦੀ ਫ਼ੋਟੋ ਖਿੱਚੋ।',
    unsure:
        'ਪੱਕਾ ਨਹੀਂ ਕਹਿ ਸਕਦਾ। ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਪੱਤੇ ਦੀ ਨੇੜਿਓਂ, ਚੰਗੀ ਰੌਸ਼ਨੀ ਵਿੱਚ ਸਾਫ਼ ਫ਼ੋਟੋ ਦੁਬਾਰਾ ਖਿੱਚੋ।',
    caution:
        'ਇਸ ਐਪ ਵਿੱਚ ਇਹ ਫ਼ਸਲ/ਬਿਮਾਰੀ ਘੱਟ ਭਰੋਸੇਯੋਗ ਹੈ। ਹੋਰ ਸੰਭਾਵਨਾਵਾਂ ਵੇਖੋ ਅਤੇ ਮਾਹਿਰ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ।',
    invalidImg:
        'ਇਹ ਫ਼ੋਟੋ ਪੜ੍ਹੀ ਨਹੀਂ ਜਾ ਸਕੀ। ਕਿਰਪਾ ਕਰਕੇ ਕੋਈ ਹੋਰ JPG/PNG/WEBP ਫ਼ੋਟੋ ਵਰਤੋ।',
    note:
        'ਇਹ ਸਿਰਫ਼ ਆਮ ਸਲਾਹ ਹੈ। ਦਵਾਈ ਅਤੇ ਮਾਤਰਾ ਲਈ ਸਥਾਨਕ ਖੇਤੀਬਾੜੀ ਅਧਿਕਾਰੀ (KVK) ਨਾਲ ਸਲਾਹ ਕਰੋ।',
    kccText:
        'ਸ਼ੱਕ ਹੋਵੇ ਤਾਂ ਕਿਸਾਨ ਕਾਲ ਸੈਂਟਰ ਨੂੰ ਮੁਫ਼ਤ ਕਾਲ ਕਰੋ: 1800-180-1551 (ਸਵੇਰੇ 6 – ਰਾਤ 10)।',
    callKcc: 'ਕਿਸਾਨ ਕਾਲ ਸੈਂਟਰ',
    confidence: 'ਭਰੋਸਾ',
    riskLow: 'ਸਿਹਤਮੰਦ ਫ਼ਸਲ',
    riskMedium: 'ਦਰਮਿਆਨਾ ਖ਼ਤਰਾ • ਨਿਗਰਾਨੀ ਅਤੇ ਇਲਾਜ ਕਰੋ',
    riskHigh: 'ਵੱਡਾ ਖ਼ਤਰਾ • ਤੁਰੰਤ ਕਾਰਵਾਈ ਕਰੋ',
    emptyHint: 'ਇੱਕ ਪੱਤੇ ਦੀ ਸਾਫ਼ ਫ਼ੋਟੋ ਖਿੱਚੋ ਜਾਂ ਗੈਲਰੀ ਤੋਂ ਚੁਣੋ।',
  ),
  AppStrings(
    code: 'en',
    label: 'English',
    subtitle:
        'Supports Tomato, Potato, Bell Pepper, Rice, Chilli & Cotton leaf diseases.',
    offlineBadge: 'Offline mode • Works without internet',
    camera: 'Camera',
    gallery: 'Gallery',
    analyzing: 'Analyzing leaf...',
    result: 'Result',
    others: 'Other possibilities',
    symptoms: 'Symptoms',
    treatment: 'Treatment',
    prevention: 'Prevention',
    unsupported:
        'This photo does not look like a supported crop leaf. Please take a clear photo of a Tomato, Potato, Bell Pepper, Rice, Chilli, or Cotton leaf.',
    unsure:
        'Not sure. Please retake a clear, close photo of one leaf in good light.',
    caution:
        'This crop/disease is less reliable in this app. Check the other possibilities and confirm with an expert.',
    invalidImg:
        'Could not read this image. Please try another JPG, PNG, or WEBP photo.',
    note:
        'General guidance only. Confirm spray and dose with your local agriculture officer (KVK).',
    kccText:
        'If in doubt, call the Kisan Call Centre (free): 1800-180-1551 (6 AM – 10 PM).',
    callKcc: 'Call Kisan Call Centre',
    confidence: 'Confidence',
    riskLow: 'Healthy • No disease',
    riskMedium: 'Medium risk • Monitor & treat',
    riskHigh: 'High risk • Act quickly',
    emptyHint: 'Take a clear photo of one leaf or pick from your gallery.',
  ),
];
