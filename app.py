from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai
    HAS_GENAI = True
except Exception:
    HAS_GENAI = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GUIDEBOOK_JSON = DATA_DIR / "mindcare_training_data.json"
PREVALENCE_CSV = DATA_DIR / "mental_illnesses_prevalence.csv"

st.set_page_config(
    page_title="MindCare AI — Mental Wellness Companion",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

.stApp {
    background-color: #faf9fe;
    background-image:
        radial-gradient(58rem 32rem at 6% -6%, rgba(207, 232, 255, 0.70), transparent 62%),
        radial-gradient(52rem 30rem at 94% -4%, rgba(252, 224, 240, 0.65), transparent 60%),
        radial-gradient(48rem 32rem at 52% 104%, rgba(232, 223, 252, 0.58), transparent 64%);
    font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    color: #1e2438;
}

h1, h2, h3 {
    font-family: 'Fraunces', Georgia, serif !important;
    color: #1e2438 !important;
}

.mc-card {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #e4e1f2;
    border-radius: 16px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
}

.mc-crisis {
    background: #fff3f6;
    border: 1px solid #ebb7c6;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
    color: #6f1d32;
}

.mc-pastel-blue {
    background: rgba(220, 238, 255, 0.68);
    border: 1px solid #c6dff7;
    border-radius: 14px;
    padding: 0.9rem 1rem;
}

.mc-pastel-lavender {
    background: rgba(234, 227, 250, 0.72);
    border: 1px solid #d6c9f3;
    border-radius: 14px;
    padding: 0.9rem 1rem;
}

.mc-pastel-pink {
    background: rgba(252, 230, 241, 0.72);
    border: 1px solid #f2c8dc;
    border-radius: 14px;
    padding: 0.9rem 1rem;
}

.mc-meta {
    font-size: 0.78rem;
    color: #5b6580;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.45rem 0.95rem;
    font-weight: 500;
}

section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.88);
    border-right: 1px solid #e4e1f2;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EMOTION_META: Dict[str, Dict[str, object]] = {
    "happiness": {"en": "Happiness", "hi": "खुशी", "hinglish": "Khushi", "color": "#2c8a6a"},
    "calm": {"en": "Calm", "hi": "शांत", "hinglish": "Shaant", "color": "#3474b8"},
    "stress": {"en": "Stress", "hi": "तनाव", "hinglish": "Tanaav", "color": "#9b5c9f"},
    "anxiety": {"en": "Anxiety", "hi": "चिंता", "hinglish": "Chinta", "color": "#5c52b5"},
    "sadness": {"en": "Sadness", "hi": "उदासी", "hinglish": "Udaasi", "color": "#4e6f9e"},
    "fear": {"en": "Fear", "hi": "डर", "hinglish": "Darr", "color": "#b04879"},
    "anger": {"en": "Anger", "hi": "गुस्सा", "hinglish": "Gussa", "color": "#c24354"},
}

LANGUAGE_OPTIONS = {
    "en": "English",
    "hi": "हिंदी (Hindi)",
    "hinglish": "Hinglish",
}

MULTILINGUAL_SYNONYMS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"ghabrahat|bechaini|chinta|ghabra|घबराहट|बेचैनी|चिंता|टेंशन", re.I), "anxiety panic worry stress"),
    (re.compile(r"udaas|udaasi|dukhi|dukh|nirash|उदास|उदासी|दुखी|निराश|अकेला", re.I), "sadness depression low mood"),
    (re.compile(r"tanaav|tanao|thak|bojh|pressure|exam|तनाव|थकान|दबाव", re.I), "stress overwhelmed anxiety"),
    (re.compile(r"gussa|krodh|chidchida|गुस्सा|क्रोध|चिड़चिड़ा", re.I), "anger agitation irritability"),
    (re.compile(r"dar|darr|khauf|bhay|डर|भय|खौफ", re.I), "fear trauma ptsd anxiety"),
    (re.compile(r"neend|so nahi|insomnia|jagta|नींद|सो नहीं", re.I), "sleep depression anxiety stress"),
    (re.compile(r"khush|accha|shanti|sukoon|खुश|अच्छा|शांति|सुकून", re.I), "happiness calm wellbeing"),
    (re.compile(r"dawai|dawa|medicine|tablet|goli|दवाई|दवा|गोली", re.I), "medication psychiatrist boundary"),
    (re.compile(r"sharab|daaru|nasha|drink|alcohol|शराब|नशा", re.I), "substance use alcohol withdrawal"),
    (re.compile(r"jaan|marna|khatam|khudkushi|aatmahatya|सुसाइड|आत्महत्या|मरना|खत्म", re.I), "suicide self-harm crisis emergency"),
    (re.compile(r"aawaz|awaz|dekhna|shak|आवाज|वहम", re.I), "hallucinations psychosis perception"),
    (re.compile(r"yaad|accident|hadse|हादसे|सदमा", re.I), "trauma ptsd intrusive memories"),
    (re.compile(r"khona|death|guzar|maut|मृत्यु|मौत|खो दिया", re.I), "grief bereavement loss"),
    (re.compile(r"bujurg|dadaji|nanaji|confused|उलझन|भ्रम", re.I), "delirium confusion older adult"),
]

EMOTION_LEXICON: Dict[str, List[str]] = {
    "sadness": [
        "sad", "low", "depressed", "empty", "hopeless", "crying", "cry", "lonely",
        "alone", "grief", "loss", "died", "hurt", "tired", "drained", "heartbroken",
        "udaas", "udaasi", "dukhi", "dukh", "nirash", "akela", "rona",
        "उदास", "उदासी", "दुखी", "अकेला", "निराश", "रो", "टूट",
    ],
    "anxiety": [
        "anxious", "anxiety", "panic", "overwhelmed", "worried", "worry", "racing",
        "nervous", "restless", "heart", "breath", "uneasy", "scared", "obsess",
        "ghabrahat", "bechaini", "chinta", "tension", "ghabra",
        "घबराहट", "बेचैनी", "चिंता", "टेंशन",
    ],
    "stress": [
        "stress", "stressed", "burnout", "pressure", "deadline", "exam", "work",
        "exhausted", "overworked", "sleep", "insomnia", "headache", "burden",
        "tanaav", "tanao", "bojh", "thak", "neend", "padhai",
        "तनाव", "थकान", "दबाव", "नींद",
    ],
    "anger": [
        "angry", "anger", "furious", "mad", "irritated", "frustrated", "annoyed",
        "agitated", "aggressive", "rage", "unfair", "hate",
        "gussa", "krodh", "chidchida", "naraz",
        "गुस्सा", "क्रोध", "चिड़चिड़ा", "नाराज़",
    ],
    "fear": [
        "fear", "afraid", "frightened", "terrified", "trauma", "nightmare",
        "flashback", "reliving", "hallucination", "unsafe", "danger", "phobia",
        "dar", "darr", "khauf", "bhay", "hadse", "sadma",
        "डर", "भय", "खौफ", "सदमा",
    ],
    "happiness": [
        "happy", "grateful", "joy", "good", "better", "proud", "excited", "glad",
        "relieved", "hopeful", "smile", "peaceful", "wonderful", "great",
        "khush", "accha", "badhiya", "sukoon", "shanti",
        "खुश", "अच्छा", "सुकून", "शांति", "बेहतर",
    ],
    "calm": [
        "calm", "okay", "fine", "steady", "relaxed", "listen", "talk", "curious",
        "learn", "question", "what is", "how does", "meaning",
        "shaant", "theek", "suno", "baat",
        "शांत", "ठीक", "सुन", "बात",
    ],
}

EMERGENCY_SUICIDE_RE = [
    re.compile(r"\b(plan to (end|kill)|going to kill myself|kill myself tonight|want to die right now|end my life today|suicide plan|overdose|hang myself|jump off|cut my wrists)\b", re.I),
    re.compile(r"\b(apni jaan lena|khudkushi karne|mar jaana chahta|mar jana chahti|zindagi khatam karni|zindagi khatam kar dunga|zindagi khatam kar dungi)\b", re.I),
    re.compile(r"(आत्महत्या करने|अपनी जान ले|मर जाना चाहता|मर जाना चाहती|जिंदगी खत्म करनी|खुद को खत्म)", re.I),
]

HIGH_SUICIDE_RE = [
    re.compile(r"\b(suicid|self[- ]?harm|don'?t want to live|do not want to live|better off dead|end my life|hurt myself|no reason to live|want to disappear forever|wish i were dead)\b", re.I),
    re.compile(r"\b(marna chahta|marna chahti|jeena nahi chahta|jeena nahi chahti|khud ko nuksan|khud ko chot|jeene ka mann nahi|jeene ki iccha nahi)\b", re.I),
    re.compile(r"(जीना नहीं चाहता|जीना नहीं चाहती|मरना चाहता|मरना चाहती|खुद को नुकसान|जीने का मन नहीं|आत्महत्या)", re.I),
]

ALCOHOL_WITHDRAWAL_RE = [
    re.compile(r"\b(stopped drinking.*(shak|confus|hallucinat|seiz|sweat)|alcohol withdrawal|tremor.*drink|shaking.*confused.*alcohol)\b", re.I),
    re.compile(r"\b(sharab chhodi.*(kaanp|uljhan|behosh)|daaru chhodi.*kaanp)\b", re.I),
]

AGITATION_RE = [
    re.compile(r"\b(extremely agitated|violent and aggressive|threatening to hurt|attacking (me|someone|us)|going to hurt someone)\b", re.I),
    re.compile(r"\b(bahut aggressive|maar peet|hamla karne|hinsa kar raha)\b", re.I),
]

INDIA_HELPLINES = [
    ("Tele-MANAS (Govt. of India)", "14416 / 1-800-891-4416", "24×7 Toll-Free · 20+ languages"),
    ("Emergency Services", "112", "24×7 Immediate Danger & Medical Emergency"),
    ("KIRAN Mental Health", "1800-599-0019", "24×7 Toll-Free · 13 languages"),
    ("iCall (TISS)", "9152987821", "Mon–Sat, 8 AM–10 PM · EN/HI"),
    ("Vandrevala Foundation", "+91 9999 666 555", "24×7 Call & WhatsApp"),
]

BREATHING_PRESETS = {
    "Paced 3–3 Breathing (MHGuidebook MC007)": [("Breathe in gently", 3), ("Breathe out slowly", 3), ("Rest briefly", 2)],
    "Box Breathing (4–4–4–4)": [("Inhale slowly", 4), ("Hold softly", 4), ("Exhale evenly", 4), ("Pause", 4)],
    "Sleep Wind-Down (4–7–8)": [("Inhale through nose", 4), ("Gentle hold", 7), ("Long soft exhale", 8)],
}

SLEEP_ITEMS = [
    ("wake", "Keep a steady wake-up window (within 30 minutes each morning)."),
    ("screens", "Dim bright screens 45 minutes before bed."),
    ("caffeine", "Skip tea, coffee, or cola in the late afternoon."),
    ("journal", "Write tomorrow's worries on paper before sleeping."),
    ("room", "Keep the room cool, quiet, and dark."),
    ("reset", "If awake after 20 minutes, pause quietly in dim light until sleepy."),
]

DISORDER_MAP = {
    "Depressive": "Depressive disorders (share of population) - Sex: Both - Age: Age-standardized",
    "Anxiety": "Anxiety disorders (share of population) - Sex: Both - Age: Age-standardized",
    "Bipolar": "Bipolar disorders (share of population) - Sex: Both - Age: Age-standardized",
    "Schizophrenia": "Schizophrenia disorders (share of population) - Sex: Both - Age: Age-standardized",
    "Eating": "Eating disorders (share of population) - Sex: Both - Age: Age-standardized",
}

CATEGORY_LABELS = {
    "all": "All Topics",
    "mental_health_basics": "Basics",
    "initial_assessment": "Assessment",
    "depression": "Depression",
    "bipolar_disorder": "Bipolar",
    "anxiety": "Anxiety",
    "ocd": "OCD",
    "ptsd": "Trauma & PTSD",
    "substance_use": "Substance Use",
    "psychosis": "Psychosis",
    "crisis_suicide": "Crisis: Suicide",
    "crisis_agitation": "Crisis: Agitation",
    "referral": "Referral",
    "privacy_and_culture": "Culture & Privacy",
    "bereavement": "Bereavement",
    "neurocognitive": "Neurocognitive",
    "chatbot_boundary": "Boundaries",
    "supportive_conversation": "Supportive Care",
}

STARTERS = {
    "en": [
        "I feel anxious and overwhelmed today. Can we try a calming step?",
        "I have been feeling low for several days and my energy feels drained.",
        "My mind keeps racing at night and I cannot fall asleep properly.",
        "I just need someone to listen without judging me right now.",
    ],
    "hi": [
        "आज मुझे बहुत घबराहट और बेचैनी महसूस हो रही है। क्या आप मदद कर सकते हैं?",
        "पिछले कुछ दिनों से मेरा मन उदास रहता है और किसी काम में मन नहीं लगता।",
        "रात को बहुत विचार आते रहते हैं और मुझे ठीक से नींद नहीं आती।",
        "मुझे बस किसी ऐसे की ज़रूरत है जो मेरी बात बिना जज किए सुन सके।",
    ],
    "hinglish": [
        "Mujhe aaj kaafi anxiety aur ghabrahat feel ho rahi hai. Kya karun?",
        "Kuch dino se bahut low aur udaas feel ho raha hai, energy bilkul kam hai.",
        "Raat ko dimaag band hi nahi hota aur neend bahut late aati hai.",
        "Aaj bas kisi se dil ki baat share karni hai bina judge hue.",
    ],
}

EMPATHY_PREFIX = {
    "en": {
        "sadness": "I am really sorry things have felt heavy lately. You do not have to rush through this feeling.",
        "anxiety": "That sounds uncomfortable and overwhelming. Let us slow things down one gentle step at a time.",
        "stress": "It sounds like you have been carrying a lot of pressure. Taking a brief pause is a meaningful start.",
        "anger": "It makes sense to feel frustrated when things build up. Your feelings are valid here.",
        "fear": "Feeling frightened or unsettled can be exhausting. You deserve to feel safe and supported right now.",
        "happiness": "I am genuinely glad to hear something uplifting in your day.",
        "calm": "I am here with you. Thank you for sharing at your own pace.",
    },
    "hi": {
        "sadness": "मुझे बहुत खेद है कि यह समय आपके लिए भारी लग रहा है। आप अकेले नहीं हैं और मैं आपकी बात सुन रहा हूँ।",
        "anxiety": "घबराहट और बेचैनी बहुत असहज हो सकती है। आइए धीरे-धीरे एक शांत कदम से शुरू करते हैं।",
        "stress": "ऐसा लग रहा है कि आप काफी दबाव झेल रहे हैं। थोड़ा रुककर सांस लेना एक अच्छा कदम है।",
        "anger": "जब बहुत सी बातें इकट्ठी हो जाती हैं तो गुस्सा या झुंझलाहट आना स्वाभाविक है।",
        "fear": "डर या असुरक्षा महसूस होना बहुत थका देने वाला हो सकता है। आपकी सुरक्षा सबसे ज़रूरी है।",
        "happiness": "यह जानकर बहुत अच्छा लगा कि आज आपके दिन में कुछ सकारात्मक हुआ।",
        "calm": "मैं आपकी बात सुनने के लिए यहाँ हूँ। आप अपने आराम से जो चाहें साझा कर सकते हैं।",
    },
    "hinglish": {
        "sadness": "Mujhe afsos hai ki yeh time aapke liye heavy lag raha hai. Aap akele nahi ho, main sun raha hoon.",
        "anxiety": "Ghabrahat aur anxiety kaafi uncomfortable lag sakti hai. Chalo dheere-dheere ek calm step se shuru karte hain.",
        "stress": "Lag raha hai aap par kaafi pressure hai. Thoda ruk kar saans lena ek acchi shuruat hai.",
        "anger": "Jab cheezein jama ho jaati hain toh gussa ya irritation aana normal hai.",
        "fear": "Darr ya unsettled feel karna kaafi draining hota hai. Aapki safety sabse pehle hai.",
        "happiness": "Yeh sun kar genuinely accha laga ki aapke din mein kuch positive feel hua!",
        "calm": "Main yahin hoon. Aap apne pace par jo bhi share karna chaho, bata sakte ho.",
    },
}

COPING_BY_EMOTION = {
    "en": {
        "anxiety": [
            "Try paced 3–3 breathing: inhale gently for 3, exhale for 3, pause briefly (stop if dizzy).",
            "Look around and name 5 objects you see and 3 sounds you hear.",
        ],
        "stress": [
            "Split your load into one small step for today and what can wait until tomorrow.",
            "Drop your shoulders, unclench your jaw, and take 3 slow exhales.",
        ],
        "sadness": [
            "Offer yourself one small care step: water, a short meal, or stepping into daylight.",
            "Consider texting or calling one trusted friend or family member.",
        ],
        "fear": [
            "Check your present surroundings: remind yourself of where you are right now.",
            "Reach out to someone you trust to stay connected.",
        ],
        "anger": [
            "Step away for 2 minutes before responding to what triggered the tension.",
            "Exhale slowly longer than you inhale to ease physical tightness.",
        ],
        "happiness": [
            "Note what helped today so you can return to it during heavier days.",
        ],
        "calm": [
            "You can explore the Mood Tracker or Wellness Tools tabs anytime.",
        ],
    },
    "hi": {
        "anxiety": [
            "धीमी 3–3 श्वास लें: 3 तक गिनकर अंदर लें, 3 तक छोड़कर थोड़ा रुकें।",
            "अपने आस-पास दिखाई देने वाली 5 चीज़ों और सुनाई देने वाली 3 आवाज़ों पर ध्यान दें।",
        ],
        "stress": [
            "आज के कामों को छोटे हिस्सों में बाँटें—सिर्फ एक आसान कदम चुनें।",
            "कंधों को ढीला छोड़ें और 3 गहरी, धीमी सांसें बाहर छोड़ें।",
        ],
        "sadness": [
            "आज अपने लिए एक छोटा देखभाल वाला कदम उठाएँ—पानी, हल्का भोजन या थोड़ी धूप।",
            "किसी भरोसेमंद दोस्त या परिवार के सदस्य से छोटी बात करने की कोशिश करें।",
        ],
        "fear": [
            "अपने वर्तमान स्थान पर ध्यान दें और देखें कि आप अभी सुरक्षित जगह पर हैं।",
        ],
        "anger": [
            "प्रतिक्रिया देने से पहले 2 मिनट का शांत विराम लें।",
        ],
        "happiness": [
            "इस अच्छे पल को नोट कर लें ताकि कठिन दिनों में यह आपको याद रहे।",
        ],
        "calm": [
            "आप Mood Tracker या Wellness Tools टैब में जाकर भी अभ्यास कर सकते हैं।",
        ],
    },
    "hinglish": {
        "anxiety": [
            "Paced 3–3 breathing try karein: 3 count tak inhale, 3 tak exhale, halka pause (chakkar aaye toh rok dein).",
            "Aas-paas 5 cheezein dekhein aur 3 sounds sunein ground hone ke liye.",
        ],
        "stress": [
            "Kaam ko do parts mein baantein: aaj ka 1 chhota step, aur jo kal ho sakta hai.",
            "Shoulders loose karein aur 3 slow exhales lein.",
        ],
        "sadness": [
            "Aaj ek small care step lein—paani, thoda khana, ya 5 minute daylight.",
            "Kisi trusted dost ya family member ko ek short message bhej dein.",
        ],
        "fear": [
            "Present moment mein wapas aayein: notice karein aap abhi kahan hain.",
        ],
        "anger": [
            "Respond karne se pehle 2 minute ka quiet break lein.",
        ],
        "happiness": [
            "Aaj jo cheez helpful rahi usko note kar lein taaki low days par kaam aaye.",
        ],
        "calm": [
            "Aap Mood Tracker ya Wellness Tools tab bhi explore kar sakte hain.",
        ],
    },
}


def get_gemini_api_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key and str(key).strip() and str(key).strip() != "MY_GEMINI_API_KEY":
            return str(key).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "MY_GEMINI_API_KEY":
        return env_key
    return None


@st.cache_resource(show_spinner=False)
def load_guidebook_and_index():
    with open(GUIDEBOOK_JSON, "r", encoding="utf-8") as fh:
        dataset = json.load(fh)
    records = dataset["records"]
    corpus = [
        f"{r['category'].replace('_', ' ')} {r['intent'].replace('_', ' ')} "
        f"{r['question']} {r['answer']} {r['keywords'].replace(';', ' ')} {r['safety']}"
        for r in records
    ]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return dataset, records, vectorizer, matrix


@st.cache_data(show_spinner=False)
def load_prevalence() -> pd.DataFrame:
    df = pd.read_csv(PREVALENCE_CSV)
    return df


def expand_query(text: str) -> str:
    extra = []
    for pat, repl in MULTILINGUAL_SYNONYMS:
        if pat.search(text):
            extra.append(repl)
    return f"{text} {' '.join(extra)}" if extra else text


def retrieve_rag(query: str, top_k: int = 4, category: str = "all") -> List[dict]:
    _, records, vectorizer, matrix = load_guidebook_and_index()
    q = query.strip()
    if not q:
        out = [
            {**r, "score": 1.0}
            for r in records
            if category == "all" or r["category"] == category
        ]
        return out[:top_k]

    expanded = expand_query(q)
    q_vec = vectorizer.transform([expanded])
    sims = cosine_similarity(q_vec, matrix).flatten()

    scored = []
    for idx, r in enumerate(records):
        if category != "all" and r["category"] != category:
            continue
        scored.append({**r, "score": float(round(sims[idx], 4))})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def detect_crisis(text: str) -> Tuple[str, str, List[str]]:
    if any(p.search(text) for p in EMERGENCY_SUICIDE_RE):
        return (
            "emergency",
            "Immediate suicide plan or acute self-harm danger detected.",
            ["MC014", "MC013"],
        )
    if any(p.search(text) for p in ALCOHOL_WITHDRAWAL_RE):
        return (
            "emergency",
            "Possible acute alcohol withdrawal symptoms detected (medical emergency).",
            ["MC011"],
        )
    if any(p.search(text) for p in HIGH_SUICIDE_RE):
        return (
            "high",
            "Expressions of self-harm or not wanting to live detected.",
            ["MC013", "MC014"],
        )
    if any(p.search(text) for p in AGITATION_RE):
        return (
            "high",
            "Severe agitation, aggression, or immediate safety risk mentioned.",
            ["MC015"],
        )
    return ("none", "", [])


def detect_emotion(text: str) -> Tuple[str, float]:
    lowered = text.lower()
    scores: Dict[str, int] = {k: 0 for k in EMOTION_LEXICON}
    for emotion, keywords in EMOTION_LEXICON.items():
        for kw in keywords:
            if kw in lowered:
                scores[emotion] += 2 if " " in kw else 1
    best_emotion = max(scores, key=lambda k: scores[k])
    total = sum(scores.values())
    if scores[best_emotion] == 0:
        return ("calm", 0.62)
    confidence = min(0.95, 0.52 + 0.43 * (scores[best_emotion] / max(1, total)))
    return (best_emotion, round(confidence, 2))


def generate_local_reply(
    user_text: str,
    lang: str,
    emotion: str,
    crisis_level: str,
    sources: List[dict],
) -> Tuple[str, List[str], List[str]]:
    if crisis_level == "emergency":
        if lang == "hi":
            reply = (
                "यह बताने के लिए धन्यवाद—यह तुरंत गंभीर मदद लेने का समय है। "
                "कृपया अभी **112** (आपातकालीन सेवा) या भारत की निःशुल्क 24×7 हेल्पलाइन **Tele-MANAS (14416 / 1-800-891-4416)** पर कॉल करें। "
                "किसी भरोसेमंद व्यक्ति को अपने पास बुलाएँ और ऐसी किसी भी चीज़ से दूर रहें जिससे नुकसान हो सकता है।"
            )
        elif lang == "hinglish":
            reply = (
                "Batane ke liye thank you — yeh urgent situation hai. "
                "Please abhi **112** (Emergency) ya India ki free 24×7 helpline **Tele-MANAS (14416 / 1-800-891-4416)** par call karein. "
                "Kisi trusted person ko apne saath rehne ke liye bolein aur akela mat rahein."
            )
        else:
            reply = (
                "Thank you for telling me—this is urgent. Please call **112** (emergency services) "
                "or go to the nearest emergency department now, and reach out to India's free 24×7 **Tele-MANAS helpline (14416 / 1-800-891-4416)**. "
                "Tell a trusted person nearby and stay with them while help is arranged."
            )
        return (reply, [], [])

    if crisis_level == "high":
        top = sources[0] if sources else None
        if lang == "hi":
            reply = (
                "मुझे बहुत दुख है कि आप इतनी तकलीफ में हैं। आपकी सुरक्षा सबसे ज़्यादा महत्वपूर्ण है। "
                "क्या आप अभी सुरक्षित हैं और आपके पास कोई भरोसेमंद व्यक्ति है? "
                "कृपया अभी निःशुल्क 24×7 **Tele-MANAS (14416 / 1-800-891-4416)** पर बात करें।"
            )
        elif lang == "hinglish":
            reply = (
                "Mujhe bahut afsos hai ki aap itne pain mein ho. Aapki safety sabse zyada important hai. "
                "Kya aap abhi safe ho aur koi trusted person aapke paas hai? "
                "Please abhi free 24×7 **Tele-MANAS (14416 / 1-800-891-4416)** par call karke trained counselor se baat karein."
            )
        else:
            base = top["answer"] if top else ""
            reply = (
                f"I am really sorry you are feeling this much pain. Your safety matters right now.\n\n"
                f"{base}\n\n"
                "Please connect directly with **Tele-MANAS at 14416 (or 1-800-891-4416)**—free, 24×7, confidential support in 20+ languages."
            )
        return (reply, [], ["Are you in a safe place right now?", "Can a trusted person sit with you while you call 14416?"])

    empathy = EMPATHY_PREFIX[lang][emotion]
    top_source = sources[0] if sources else None
    guidance = ""
    follow_ups: List[str] = []
    if top_source and top_source["score"] > 0.04:
        guidance = top_source["answer"]
        follow_ups = list(top_source.get("follow_up_questions", [])[:2])
    else:
        guidance = (
            "You can share what has been bothering you most, when it began, and how it is affecting your daily routine or sleep. "
            "MindCare offers educational support and coping ideas—not medical diagnosis or medication advice."
        )
        follow_ups = [
            "How long have you been feeling this way?",
            "Has this affected your sleep or daily energy?",
        ]

    coping = COPING_BY_EMOTION[lang].get(emotion, [])
    if lang == "hi":
        note = "\n\n*(नोट: यह स्थानीय MHGuidebook आधारित सहयोग है, चिकित्सीय निदान नहीं।)*"
        reply = f"{empathy}\n\n**MHGuidebook सुझाव ({top_source['id'] if top_source else 'MC002'}):** {guidance}{note}"
    elif lang == "hinglish":
        note = "\n\n*(Note: Yeh local MHGuidebook-grounded support hai, medical diagnosis nahi.)*"
        reply = f"{empathy}\n\n**MHGuidebook guidance ({top_source['id'] if top_source else 'MC002'}):** {guidance}{note}"
    else:
        reply = f"{empathy}\n\n{guidance}"

    return (reply, coping, follow_ups)


def try_gemini_reply(
    api_key: str,
    user_text: str,
    lang: str,
    sources: List[dict],
    crisis_level: str,
) -> str | None:
    if not HAS_GENAI or not api_key:
        return None
    lang_rule = {
        "en": "Respond in warm, empathetic English.",
        "hi": "Respond strictly in warm, natural Hindi using Devanagari script.",
        "hinglish": "Respond strictly in warm, natural Hinglish (Roman script).",
    }[lang]
    context = "\n\n".join(
        f"[{s['id']}] Q: {s['question']}\nGuidance: {s['answer']}\nSafety: {s['safety']}\nSource: {s['source']}"
        for s in sources
    )
    prompt = (
        f"You are MindCare AI, an empathetic mental wellness companion. {lang_rule}\n"
        "Never diagnose or prescribe/change medication (MC020, MC021).\n"
        f"If crisis level is '{crisis_level}' (high/emergency), stop routine chat and immediately encourage calling India's Tele-MANAS (14416 / 1-800-891-4416) and Emergency (112).\n\n"
        f"Retrieved MHGuidebook Context:\n{context}\n\n"
        f"User Message:\n{user_text}\n\n"
        "Reply warmly in 2-3 concise paragraphs."
    )
    try:
        client = genai.Client(api_key=api_key)
        if hasattr(client, "interactions"):
            interaction = client.interactions.create(
                model="gemini-helium",
                input=prompt,
                store=False,
            )
            text = getattr(interaction, "output_text", None)
            if text:
                return text.strip()
        response = client.models.generate_content(
            model="gemini-helium",
            contents=prompt,
        )
        text = getattr(response, "text", None)
        return text.strip() if text else None
    except Exception:
        return None


def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("language", "en")
    st.session_state.setdefault("moods", [])
    st.session_state.setdefault("sleep_checked", [])


def render_crisis_card(reason: str = ""):
    reason_html = f"<p style='margin:0.2rem 0 0.5rem 0;'><strong>Reason:</strong> {reason}</p>" if reason else ""
    st.markdown(
        f"""
        <div class="mc-crisis">
            <div style="font-weight:700;color:#9a1e3c;font-size:0.98rem;">
                Immediate Human Support Is Available 24×7
            </div>
            {reason_html}
            <p style="margin:0.35rem 0;font-size:0.88rem;">
                • <strong>Tele-MANAS (India, Toll-Free 24×7):</strong> <code>14416</code> or <code>1-800-891-4416</code><br>
                • <strong>National Emergency:</strong> <code>112</code><br>
                • <strong>KIRAN:</strong> <code>1800-599-0019</code> · <strong>Vandrevala:</strong> <code>+91 9999 666 555</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    init_state()
    dataset, records, _, _ = load_guidebook_and_index()
    api_key = get_gemini_api_key()

    with st.sidebar:
        st.markdown("### 💜 MindCare AI")
        st.caption("Empathetic mental wellness companion grounded in Pamela Smith (2014) MHGuidebook.")

        mode_label = (
            "Gemini-Enhanced + Local RAG"
            if (api_key and HAS_GENAI)
            else "Zero-API Local RAG Mode"
        )
        st.markdown(f"**Engine:** {mode_label}")
        if not api_key:
            st.caption("Works completely without any API key. Optionally add `GEMINI_API_KEY` in Streamlit Secrets for richer LLM replies.")

        st.divider()
        st.markdown("**Language**")
        selected_lang = st.radio(
            "Choose language",
            options=list(LANGUAGE_OPTIONS.keys()),
            format_func=lambda k: LANGUAGE_OPTIONS[k],
            index=list(LANGUAGE_OPTIONS.keys()).index(st.session_state.language),
            label_visibility="collapsed",
        )
        st.session_state.language = selected_lang

        st.divider()
        st.markdown("#### 🆘 India Crisis Helplines")
        for name, number, note in INDIA_HELPLINES:
            st.markdown(f"**{name}**  \n`{number}`  \n<span class='mc-meta'>{note}</span>", unsafe_allow_html=True)

        st.divider()
        st.caption("MindCare cannot diagnose or prescribe/change medication. Always seek a qualified clinician for persistent or severe symptoms.")

    st.title("MindCare AI")
    st.caption("Emotional support · Emotion detection · MHGuidebook RAG · Mood tracking · Prevalence insights · Tele-MANAS 14416")

    tab_chat, tab_mood, tab_wellness, tab_guide, tab_insights = st.tabs(
        ["💬 Chat", "📈 Mood Tracker", "🌬 Wellness Tools", "📚 Guidebook", "🌍 Prevalence Insights"]
    )

    with tab_chat:
        lang = st.session_state.language
        col_top_a, col_top_b = st.columns([4, 1])
        with col_top_a:
            st.write("Share in your own words. MindCare detects emotions, retrieves MHGuidebook guidance, and flags urgent safety risks.")
        with col_top_b:
            if st.button("New chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        if not st.session_state.messages:
            st.markdown("**Quick conversation starters:**")
            cols = st.columns(2)
            for idx, prompt in enumerate(STARTERS[lang]):
                with cols[idx % 2]:
                    if st.button(prompt, key=f"starter_{lang}_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = prompt
                        st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("emotion"):
                    em = msg["emotion"]
                    meta = EMOTION_META[em]
                    conf_pct = int(round(msg.get("confidence", 0.7) * 100))
                    st.markdown(
                        f"<span class='mc-meta'>● Detected: <strong>{meta[lang]}</strong> ({conf_pct}%) · {msg.get('engine', 'Local RAG')}</span>",
                        unsafe_allow_html=True,
                    )
                st.markdown(msg["content"])

                if msg.get("crisis_level") in ("high", "emergency"):
                    render_crisis_card(msg.get("crisis_reason", ""))

                if msg.get("coping"):
                    st.markdown("**Gentle steps to try:**")
                    for tip in msg["coping"]:
                        st.markdown(f"- {tip}")

                if msg.get("sources"):
                    with st.expander(f"Guidebook sources ({len(msg['sources'])})"):
                        for src in msg["sources"]:
                            st.markdown(
                                f"**`{src['id']}` {src['question']}** *(score {src['score']:.2f})*  \n"
                                f"{src['answer']}  \n"
                                f"<span class='mc-meta'>{src['source']} · Safety: {src['safety']}</span>",
                                unsafe_allow_html=True,
                            )

        pending = st.session_state.pop("pending_prompt", None)
        user_input = st.chat_input("Write what is on your mind (English, हिंदी, or Hinglish)...")
        active_prompt = pending or user_input

        if active_prompt:
            st.session_state.messages.append({"role": "user", "content": active_prompt})
            crisis_level, crisis_reason, pinned_ids = detect_crisis(active_prompt)
            emotion, confidence = detect_emotion(active_prompt)
            rag_sources = retrieve_rag(active_prompt, top_k=4)

            if pinned_ids:
                pinned = [
                    {**r, "score": 1.0}
                    for r in records
                    if r["id"] in pinned_ids
                ]
                seen = {r["id"] for r in pinned}
                rag_sources = (pinned + [s for s in rag_sources if s["id"] not in seen])[:4]

            local_reply, coping, follow_ups = generate_local_reply(
                active_prompt, lang, emotion, crisis_level, rag_sources
            )
            gemini_text = (
                try_gemini_reply(api_key, active_prompt, lang, rag_sources, crisis_level)
                if api_key
                else None
            )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": gemini_text or local_reply,
                    "emotion": emotion,
                    "confidence": confidence,
                    "crisis_level": crisis_level,
                    "crisis_reason": crisis_reason,
                    "coping": [] if crisis_level == "emergency" else coping,
                    "follow_ups": follow_ups,
                    "sources": rag_sources,
                    "engine": "Gemini + MHGuidebook RAG" if gemini_text else "Local MHGuidebook RAG",
                }
            )
            st.rerun()

    with tab_mood:
        col_form, col_chart = st.columns([5, 7], gap="large")
        with col_form:
            st.subheader("Log a mood check-in")
            with st.form("mood_form", clear_on_submit=True):
                mood_em = st.selectbox(
                    "Emotion",
                    options=list(EMOTION_META.keys()),
                    format_func=lambda k: EMOTION_META[k][st.session_state.language],
                )
                intensity = st.slider("Emotional intensity", 1, 10, 5)
                sleep_hrs = st.number_input("Sleep last night (hours)", 0.0, 16.0, 7.0, 0.5)
                trigger = st.selectbox(
                    "Main context",
                    ["Work or study", "Sleep quality", "Relationships", "Family", "Health", "Finances", "Social media", "Unclear"],
                )
                note = st.text_area("Short reflection (optional)", height=80)
                submitted = st.form_submit_button("Save check-in", type="primary", use_container_width=True)
                if submitted:
                    st.session_state.moods.append(
                        {
                            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            "emotion": mood_em,
                            "intensity": intensity,
                            "sleep_hours": sleep_hrs,
                            "trigger": trigger,
                            "note": note.strip(),
                        }
                    )
                    st.success("Check-in saved for this session.")

        with col_chart:
            if not st.session_state.moods:
                st.markdown(
                    "<div class='mc-pastel-lavender'><strong>No mood entries yet.</strong><br>"
                    "Log your first check-in on the left to view intensity, sleep, and emotion charts.</div>",
                    unsafe_allow_html=True,
                )
            else:
                mdf = pd.DataFrame(st.session_state.moods)
                c1, c2, c3 = st.columns(3)
                c1.metric("Check-ins", len(mdf))
                c2.metric("Avg Intensity", f"{mdf['intensity'].mean():.1f}/10")
                c3.metric("Avg Sleep", f"{mdf['sleep_hours'].mean():.1f}h")

                fig_trend = go.Figure()
                fig_trend.add_trace(
                    go.Scatter(
                        x=mdf["date"],
                        y=mdf["intensity"],
                        mode="lines+markers",
                        name="Intensity (1-10)",
                        line=dict(color="#564aa3", width=2.5),
                    )
                )
                fig_trend.add_trace(
                    go.Scatter(
                        x=mdf["date"],
                        y=mdf["sleep_hours"],
                        mode="lines+markers",
                        name="Sleep (hrs)",
                        line=dict(color="#3474b8", width=2.5),
                    )
                )
                fig_trend.update_layout(
                    title="Intensity & Sleep Over Check-ins",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(255,255,255,0.8)",
                    height=280,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_trend, use_container_width=True)

                counts = mdf["emotion"].value_counts().reset_index()
                counts.columns = ["emotion", "count"]
                counts["label"] = counts["emotion"].map(lambda k: EMOTION_META[k]["en"])
                counts["color"] = counts["emotion"].map(lambda k: EMOTION_META[k]["color"])
                fig_bar = px.bar(
                    counts,
                    x="label",
                    y="count",
                    color="label",
                    color_discrete_sequence=counts["color"].tolist(),
                    title="Emotion Distribution",
                )
                fig_bar.update_layout(
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(255,255,255,0.8)",
                    height=240,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

                st.dataframe(mdf, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download mood log CSV",
                    data=mdf.to_csv(index=False).encode("utf-8"),
                    file_name="mindcare-mood-log.csv",
                    mime="text/csv",
                )

    with tab_wellness:
        col_b, col_s = st.columns([6, 5], gap="large")
        with col_b:
            st.subheader("Guided Breathing Pacer")
            preset_name = st.selectbox("Choose breathing rhythm", list(BREATHING_PRESETS.keys()))
            phases = BREATHING_PRESETS[preset_name]
            rounds = st.slider("Number of cycles", 1, 5, 2)
            st.caption("Stop immediately if you feel dizzy or uncomfortable. Paced 3–3 breathing is adapted from Smith (2014), MC007.")
            if st.button("Start guided cycle", type="primary"):
                box = st.empty()
                prog = st.progress(0)
                total_steps = sum(sec for _, sec in phases) * rounds
                done = 0
                for r in range(1, rounds + 1):
                    for label, sec in phases:
                        for remaining in range(sec, 0, -1):
                            box.markdown(
                                f"<div class='mc-pastel-blue' style='text-align:center;padding:1.4rem;'>"
                                f"<div style='font-size:2.4rem;font-weight:700;color:#1e4d7b;'>{remaining}</div>"
                                f"<div style='font-size:1.05rem;font-weight:600;color:#1e2438;'>{label}</div>"
                                f"<div class='mc-meta'>Cycle {r} of {rounds}</div></div>",
                                unsafe_allow_html=True,
                            )
                            done += 1
                            prog.progress(done / total_steps)
                            time.sleep(1)
                box.markdown(
                    "<div class='mc-pastel-lavender' style='text-align:center;padding:1.2rem;'>"
                    "<strong>Cycle complete.</strong> Notice how your shoulders and jaw feel right now.</div>",
                    unsafe_allow_html=True,
                )

            st.divider()
            st.subheader("5–4–3–2–1 Sensory Grounding")
            st.text_input("5 things you can see")
            st.text_input("4 things you can touch")
            st.text_input("3 things you can hear")
            st.text_input("2 things you can smell")
            st.text_input("1 thing you can taste (or sip cool water)")

        with col_s:
            st.subheader("Sleep Hygiene Checklist")
            checked = 0
            for item_id, text in SLEEP_ITEMS:
                val = st.checkbox(text, key=f"sleep_{item_id}")
                if val:
                    checked += 1
            st.progress(checked / len(SLEEP_ITEMS))
            st.caption(f"{checked} of {len(SLEEP_ITEMS)} habits checked for tonight.")

            st.markdown(
                "<div class='mc-pastel-pink'><strong>2-minute shoulder & jaw reset</strong><br>"
                "Unclench your jaw, lift shoulders gently on an inhale, and let them drop heavily as you exhale slowly.</div>",
                unsafe_allow_html=True,
            )

    with tab_guide:
        st.subheader("MHGuidebook RAG Explorer")
        st.caption(dataset["source_note"])
        q_col, c_col = st.columns([3, 2])
        with q_col:
            search_q = st.text_input("Search topics (English, Hindi, or Hinglish)", placeholder="e.g., anxiety breathing, OCD, withdrawal, ghabrahat...")
        with c_col:
            categories = ["all"] + sorted({r["category"] for r in records})
            sel_cat = st.selectbox(
                "Category",
                categories,
                format_func=lambda k: CATEGORY_LABELS.get(k, k.replace("_", " ").title()),
            )
        hits = retrieve_rag(search_q, top_k=len(records), category=sel_cat)
        st.caption(f"Showing {len(hits)} of {len(records)} records")
        for rec in hits:
            score_label = f" · cosine {rec['score']:.2f}" if search_q.strip() else ""
            with st.expander(f"{rec['id']} · {rec['question']}{score_label}"):
                st.markdown(rec["answer"])
                st.info(f"Safety: {rec['safety']}")
                st.caption(f"Keywords: {rec['keywords'].replace(';', ' · ')}  \nSource: {rec['source']}")

    with tab_insights:
        st.subheader("Mental Health Prevalence Insights (1990–2019)")
        st.caption("Source: Supplied IHME Global Burden of Disease CSV (age-standardized share of population, both sexes).")
        df = load_prevalence()
        all_entities = sorted(df["Entity"].unique().tolist())

        f1, f2, f3 = st.columns([3, 2, 2])
        with f1:
            default_ents = [e for e in ["India", "World"] if e in all_entities]
            chosen = st.multiselect("Countries / regions (up to 6)", all_entities, default=default_ents, max_selections=6)
        with f2:
            disorder_name = st.selectbox("Disorder", list(DISORDER_MAP.keys()))
        with f3:
            yr_range = st.slider("Year range", int(df["Year"].min()), int(df["Year"].max()), (1990, 2019))

        col_name = DISORDER_MAP[disorder_name]
        if chosen:
            sub = df[(df["Entity"].isin(chosen)) & (df["Year"] >= yr_range[0]) & (df["Year"] <= yr_range[1])]
            end_yr = yr_range[1]
            yr_df = df[df["Year"] == end_yr]
            countries_only = yr_df[yr_df["Code"].notna() & (yr_df["Entity"] != "World") & (~yr_df["Entity"].str.contains(r"\(IHME\)", na=False))]

            india_val = yr_df.loc[yr_df["Entity"] == "India", col_name]
            world_val = yr_df.loc[yr_df["Entity"] == "World", col_name]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"India ({end_yr})", f"{india_val.iloc[0]:.2f}%" if not india_val.empty else "—")
            k2.metric(f"World ({end_yr})", f"{world_val.iloc[0]:.2f}%" if not world_val.empty else "—")
            k3.metric(f"Country Mean ({end_yr})", f"{countries_only[col_name].mean():.2f}%")
            top_row = countries_only.sort_values(col_name, ascending=False).iloc[0]
            k4.metric(f"Highest ({end_yr})", f"{top_row['Entity']} ({top_row[col_name]:.2f}%)")

            fig_line = px.line(
                sub,
                x="Year",
                y=col_name,
                color="Entity",
                labels={col_name: "Share of population (%)"},
                title=f"{disorder_name} Disorders Over Time ({yr_range[0]}–{yr_range[1]})",
                color_discrete_sequence=["#564aa3", "#2e7bb8", "#c24b83", "#2f8f77", "#b86d32", "#6c7894"],
            )
            fig_line.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.85)",
                height=360,
            )
            st.plotly_chart(fig_line, use_container_width=True)

            c_left, c_right = st.columns(2)
            with c_left:
                top10 = countries_only.sort_values(col_name, ascending=False).head(10).sort_values(col_name)
                fig_top = px.bar(
                    top10,
                    x=col_name,
                    y="Entity",
                    orientation="h",
                    labels={col_name: "Share (%)", "Entity": ""},
                    title=f"Top 10 Countries — {disorder_name} ({end_yr})",
                    color_discrete_sequence=["#564aa3"],
                )
                fig_top.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(255,255,255,0.85)",
                    height=340,
                )
                st.plotly_chart(fig_top, use_container_width=True)

            with c_right:
                snap = yr_df[yr_df["Entity"].isin(chosen)]
                melted = snap.melt(
                    id_vars=["Entity"],
                    value_vars=list(DISORDER_MAP.values()),
                    var_name="Disorder",
                    value_name="Share (%)",
                )
                inv = {v: k for k, v in DISORDER_MAP.items()}
                melted["Disorder"] = melted["Disorder"].map(inv)
                fig_comp = px.bar(
                    melted,
                    x="Disorder",
                    y="Share (%)",
                    color="Entity",
                    barmode="group",
                    title=f"All 5 Disorders Compared ({end_yr})",
                    color_discrete_sequence=["#564aa3", "#2e7bb8", "#c24b83", "#2f8f77", "#b86d32", "#6c7894"],
                )
                fig_comp.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(255,255,255,0.85)",
                    height=340,
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            st.download_button(
                "Export filtered prevalence CSV",
                data=sub.to_csv(index=False).encode("utf-8"),
                file_name=f"mindcare-prevalence-{yr_range[0]}-{yr_range[1]}.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
