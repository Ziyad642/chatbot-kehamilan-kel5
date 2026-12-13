import pickle
import random
import re
from collections import Counter
import numpy as np
import streamlit as st

st.set_page_config(page_title="Chatbot Informasi Kehamilan & Nutrisi Janin", page_icon="🤰", layout="centered")

SLANG_MAP = {
    "yg": "yang", "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak",
    "gmn": "bagaimana", "gimana": "bagaimana", "dmn": "dimana", "kpn": "kapan",
    "brp": "berapa", "tdk": "tidak", "blm": "belum", "udh": "sudah", "sdh": "sudah",
    "dgn": "dengan", "utk": "untuk", "dr": "dari", "sy": "saya", "aku": "saya",
    "bunda": "ibu", "bun": "ibu", "debay": "bayi", "bumil": "hamil"
}

STOPWORDS_ID = {
    "yang", "di", "ke", "dari", "dan", "atau", "untuk", "pada", "dengan", "adalah",
    "ini", "itu", "saya", "kamu", "anda", "kita", "mereka", "nya", "ada",
    "tidak", "bisa", "dapat", "akan", "sudah", "belum", "masih", "mau", "ingin",
    "jika", "kalau", "bila", "agar", "supaya", "sebagai", "oleh", "dalam", "saat",
    "kah", "lah", "pun", "saja", "aja", "kok", "dong"
}

def simple_stem_id(word: str) -> str:
    if len(word) <= 4:
        return word
    for suf in ("kannya", "annya", "nya", "lah", "kah", "kan", "an", "i"):
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            word = word[:-len(suf)]
            break
    for pre in ("meng", "meny", "mend", "ment", "mem", "men", "peng", "peny", "pem", "pen", "ber", "ter", "per", "di", "ke", "se"):
        if word.startswith(pre) and len(word) - len(pre) >= 4:
            word = word[len(pre):]
            break
    return word

def preprocess_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    norm_tokens = []
    for t in tokens:
        mapped = SLANG_MAP.get(t, t)
        norm_tokens.extend(mapped.split())
    cleaned = [simple_stem_id(t) for t in norm_tokens if t not in STOPWORDS_ID and len(t) > 1]
    return cleaned if cleaned else norm_tokens

@st.cache_resource
def load_model(path: str = "chatbot_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def predict_intent(text: str, model_data: dict, threshold: float = 0.08):
    tokens = preprocess_text(text)
    vocab = model_data["vocab"]
    idf = model_data["idf"]
    vec = np.zeros(len(vocab), dtype=float)
    counts = Counter(tokens)
    total = len(tokens) if tokens else 1
    for tok, cnt in counts.items():
        if tok in vocab:
            j = vocab[tok]
            vec[j] = (cnt / total) * idf[j]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm

    if model_data.get("model_type") == "logistic_regression":
        logits = vec @ model_data["W"] + model_data["b"]
        logits = logits - logits.max()
        exp_p = np.exp(logits)
        probs_arr = exp_p / exp_p.sum()
    else:
        log_probs = vec @ model_data["feature_log_prob"].T + model_data["class_log_prior"]
        log_probs = log_probs - log_probs.max()
        exp_p = np.exp(log_probs)
        probs_arr = exp_p / exp_p.sum()

    best_idx = int(np.argmax(probs_arr))
    best_tag = model_data["classes"][best_idx]
    conf = float(probs_arr[best_idx])

    if conf < threshold:
        reply = "Maaf, saya belum memahami pertanyaan Anda. Silakan tanyakan seputar keluhan kehamilan, konsultasi dokter, pergerakan janin, atau nutrisi ibu hamil."
    else:
        reply = random.choice(model_data["responses"][best_tag])
    return reply, best_tag, conf

model_data = load_model()
model_label = "Logistic Regression" if model_data.get("model_type") == "logistic_regression" else "Multinomial Naive Bayes"

st.title("🤰 Chatbot Informasi Kehamilan & Nutrisi Janin")
st.caption(f"Kelompok 5 • Model Terbaik: TF-IDF + {model_label} (Dataset Kaggle)")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Halo! Silakan tanyakan informasi seputar kehamilan, nutrisi janin, jadwal konsultasi dokter, atau keluhan selama kehamilan."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ketik pertanyaan seputar kehamilan di sini..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply, tag, conf = predict_intent(prompt, model_data)
    response_text = f"{reply}\n\n`Intent: {tag} | Confidence: {conf*100:.1f}%`"
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    with st.chat_message("assistant"):
        st.markdown(response_text)