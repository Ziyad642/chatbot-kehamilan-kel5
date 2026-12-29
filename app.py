import pickle
import re
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Chatbot Informasi Kehamilan & Nutrisi Janin",
    page_icon="🤰",
    layout="centered",
)

SLANG_MAP = {
    "yg": "yang", "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak",
    "gmn": "bagaimana", "gimana": "bagaimana", "dmn": "dimana", "kpn": "kapan",
    "brp": "berapa", "tdk": "tidak", "blm": "belum", "udh": "sudah", "sdh": "sudah",
    "dgn": "dengan", "utk": "untuk", "dr": "dari", "sy": "saya", "aku": "saya",
    "bunda": "ibu", "bun": "ibu", "debay": "bayi", "bumil": "hamil", "dok": "dokter",
    "mgg": "minggu", "bln": "bulan", "thn": "tahun", "kmrn": "kemarin", "bgt": "banget",
    "tp": "tetapi", "tapi": "tetapi", "kalo": "kalau", "kl": "kalau", "krn": "karena"
}

STOPWORDS_ID = {
    "yang", "di", "ke", "dari", "dan", "atau", "untuk", "pada", "dengan", "adalah",
    "ini", "itu", "saya", "kamu", "anda", "kita", "mereka", "nya", "ada",
    "tidak", "bisa", "dapat", "akan", "sudah", "belum", "masih", "mau", "ingin",
    "jika", "kalau", "bila", "agar", "supaya", "sebagai", "oleh", "dalam", "saat",
    "kah", "lah", "pun", "saja", "aja", "kok", "dong", "ya", "halo", "dokter",
    "terima", "kasih", "mohon", "tolong", "tanya", "selamat", "pagi", "siang", "sore", "malam"
}

GREETING_WORDS = {
    "halo", "hallo", "hello", "hai", "hi", "hey", "hei", "helo", "haloo",
    "assalamualaikum", "salam", "permisi", "selamat", "pagi", "siang", "sore", "malam"
}

THANKS_WORDS = {"terima", "kasih", "makasih", "thanks", "thank", "tq", "thx", "nuhun"}
GENERIC_WORDS = {
    "hari", "bagaimana", "gimana", "gmn", "apa", "kenapa", "mengapa", "siapa",
    "dimana", "dmn", "kapan", "kpn", "berapa", "brp", "sekarang", "besok",
    "kemarin", "tadi", "orang", "bikin", "buat", "tahu", "tau", "bisa", "boleh", "cara"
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


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    norm = []
    for t in tokens:
        norm.extend(SLANG_MAP.get(t, t).split())
    cleaned = [simple_stem_id(t) for t in norm if t not in STOPWORDS_ID and len(t) > 1]
    return " ".join(cleaned if cleaned else norm)


@st.cache_resource
def load_model(path: str = "chatbot_alodokter_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def jawab_chatbot(query: str, bundle: dict, min_similarity: float = 0.25) -> dict:
    raw_words = re.sub(r"[^a-z\s]", " ", query.lower()).split()

    if raw_words and len(raw_words) <= 4 and all(
        w in GREETING_WORDS or w in {"ibu", "bunda", "bun", "dok", "bot", "admin", "kak", "min", "apa", "kabar"}
        for w in raw_words
    ):
        if any(w in GREETING_WORDS for w in raw_words):
            return {
                "jawaban": "Halo! Silakan tanyakan keluhan kehamilan, nutrisi janin, jadwal periksa, atau persalinan.",
                "tag": "sapaan",
                "score": 1.0,
                "dokter": "-",
                "judul_ref": "",
                "url": "",
            }

    if raw_words and len(raw_words) <= 4 and any(w in THANKS_WORDS for w in raw_words):
        return {
            "jawaban": "Sama-sama! Semoga sehat selalu ya. Silakan bertanya kembali jika masih ada yang ingin ditanyakan.",
            "tag": "terima_kasih",
            "score": 1.0,
            "dokter": "-",
            "judul_ref": "",
            "url": "",
        }

    clean_q = preprocess_text(query)
    if not clean_q.strip():
        return {
            "jawaban": "Maaf, pertanyaan belum dapat dipahami. Coba tuliskan keluhan atau topik kehamilan Anda.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "judul_ref": "",
            "url": "",
        }

    vectorizer = bundle["retrieval_vectorizer"]
    tfidf_matrix = bundle["tfidf_matrix"]
    # Pastikan minimal ada 1 kata kunci bermakna (bukan hanya kata tanya/umum) yang dikenal model
    vocab = vectorizer.vocabulary_
    meaningful_hits = [
        tok for tok in clean_q.split()
        if tok in vocab and tok not in GENERIC_WORDS
    ]
    if not meaningful_hits:
        return {
            "jawaban": "Maaf, pertanyaan tersebut di luar topik kehamilan atau belum ditemukan jawabannya di basis data kami. Silakan tanyakan seputar keluhan, nutrisi janin, USG, atau persalinan.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "judul_ref": "",
            "url": "",
        }

    q_vec = vectorizer.transform([clean_q])

    if q_vec.nnz == 0:
        return {
            "jawaban": "Maaf, saya belum menemukan informasi terkait di basis data kehamilan. Silakan tanyakan seputar keluhan, nutrisi janin, USG, atau persalinan.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "judul_ref": "",
            "url": "",
        }

    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])

    if best_score < min_similarity:
        return {
            "jawaban": "Maaf, pertanyaan tersebut di luar topik kehamilan atau belum ditemukan jawabannya di basis data kami.",
            "tag": "unknown",
            "score": best_score,
            "dokter": "-",
            "judul_ref": "",
            "url": "",
        }

    return {
        "jawaban": bundle["answers"][best_idx],
        "tag": bundle["tags"][best_idx],
        "score": best_score,
        "dokter": bundle["doctors"][best_idx],
        "judul_ref": bundle["titles"][best_idx],
        "url": bundle["urls"][best_idx],
    }


bundle = load_model()
best_clf_name = bundle.get("best_clf_name", "Logistic Regression")

st.title("🤰 Chatbot Informasi Kehamilan & Nutrisi Janin")
st.caption(f"Kelompok 5 • Dataset Alodokter Q&A (3.000 baris) • Klasifikasi Terbaik: {best_clf_name}")

with st.expander("Catatan Penting"):
    st.write(
        "Chatbot ini bersifat informatif berdasarkan data tanya-jawab Alodokter (Hugging Face `agufsamudra/alodokter-qna`, "
        "diperbarui Desember 2024) dan **tidak menggantikan** pemeriksaan maupun diagnosis langsung oleh dokter."
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Halo! Silakan tanyakan seputar keluhan kehamilan, nutrisi janin, jadwal periksa, atau persalinan."
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ketik pertanyaan seputar kehamilan di sini..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hasil = jawab_chatbot(prompt, bundle)
    parts = [hasil["jawaban"]]
    meta = f"`Topik: {hasil['tag']} | Kemiripan: {hasil['score']*100:.1f}%`"
    if hasil["dokter"] and hasil["dokter"] != "-":
        meta += f"  \nDijawab oleh: **{hasil['dokter']}**"
    if hasil.get("url"):
        meta += f" • [Sumber Alodokter]({hasil['url']})"
    parts.append(meta)

    response_text = "\n\n".join(parts)
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    with st.chat_message("assistant"):
        st.markdown(response_text)