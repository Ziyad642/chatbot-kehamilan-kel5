import pickle
import re
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Chatbot Kehamilan & Nutrisi Janin",
    page_icon="🌿",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #F3F8F5 0%, #FFFFFF 55%, #F7FAF8 100%);
    color: #1A2E25;
}

section[data-testid="stSidebar"] {
    background-color: #1B4332;
    color: #F3F8F5;
}
section[data-testid="stSidebar"] * {
    color: #EAF4EE !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #FFFFFF !important;
    border-radius: 12px;
    width: 100%;
    font-weight: 600;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 5.5rem;
    max-width: 780px;
}

.hero-card {
    background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #40916C 100%);
    color: #FFFFFF;
    padding: 1.65rem 1.8rem;
    border-radius: 22px;
    box-shadow: 0 12px 28px rgba(27, 67, 50, 0.16);
    margin-bottom: 1.25rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    color: #E9F5EE;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.7rem;
}
.hero-title {
    font-size: 1.7rem;
    font-weight: 700;
    line-height: 1.25;
    margin: 0 0 0.45rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.92rem;
    line-height: 1.5;
    color: #E0F0E7;
    margin: 0;
}

.quick-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #4A6357;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.45rem;
}
.stButton > button {
    background-color: #FFFFFF;
    color: #1B4332;
    border: 1px solid #D1E3D8;
    border-radius: 14px;
    padding: 0.55rem 0.85rem;
    font-size: 0.84rem;
    font-weight: 500;
    box-shadow: 0 2px 6px rgba(27, 67, 50, 0.05);
    text-align: left;
}
.stButton > button:hover {
    background-color: #E9F5EE;
    border-color: #52B788;
    color: #1B4332;
}

div[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E2ECE6;
    border-radius: 18px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 3px 10px rgba(27, 67, 50, 0.04);
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    color: #1E3229;
    font-size: 0.94rem;
    line-height: 1.62;
}

.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.75rem;
    padding-top: 0.65rem;
    border-top: 1px dashed #D8E6DE;
    align-items: center;
}
.meta-pill {
    display: inline-block;
    background: #EEF6F1;
    color: #1B4332;
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
}
.meta-pill-score { background: #FEF6E0; color: #8A5A00; }
.meta-pill-doc { background: #F1F5F9; color: #334155; }
.meta-link {
    display: inline-block;
    background: #1B4332;
    color: #FFFFFF !important;
    text-decoration: none;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
}

/* samakan warna bar atas & bawah dengan tema terang */
header[data-testid="stHeader"],
header[data-testid="stHeader"] > div {
    background: #F3F8F5 !important;
    color: #1B4332 !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] a {
    color: #1B4332 !important;
    fill: #1B4332 !important;
}

div[data-testid="stBottom"],
div[data-testid="stBottom"] > div,
div[data-testid="stBottomBlockContainer"] {
    background: #F7FAF8 !important;
    border-top: 1px solid #E2ECE6 !important;
}

/* perbaiki avatar kotak hitam */
div[data-testid="stChatMessage"] > div:first-child,
div[data-testid="stChatMessage"] > div:first-child > div,
div[data-testid="stChatMessage"] [data-testid^="chatAvatarIcon"],
div[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] {
    background: #E9F5EE !important;
    color: #1B4332 !important;
    border-radius: 10px !important;
}

/* perbaiki kotak ketik & teks placeholder */
div[data-testid="stChatInput"],
div[data-testid="stChatInput"] > div {
    background-color: #FFFFFF !important;
    border-radius: 16px !important;
}
div[data-testid="stChatInput"] > div {
    border: 1.5px solid #B7D4C3 !important;
    box-shadow: 0 4px 14px rgba(27, 67, 50, 0.08) !important;
}
div[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #1A2E25 !important;
    caret-color: #1B4332 !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #5C7367 !important;
    opacity: 1 !important;
}
div[data-testid="stChatInput"] button {
    background-color: #1B4332 !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}
div[data-testid="stChatInput"] button svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

.sidebar-card {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
    padding: 0.8rem 0.9rem;
    font-size: 0.82rem;
    line-height: 1.5;
    margin-bottom: 0.85rem;
}

#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# kamus normalisasi kata tidak baku
SLANG = {
    "yg": "yang", "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak",
    "gmn": "bagaimana", "gimana": "bagaimana", "dmn": "dimana", "kpn": "kapan",
    "brp": "berapa", "tdk": "tidak", "blm": "belum", "udh": "sudah", "sdh": "sudah",
    "dgn": "dengan", "utk": "untuk", "dr": "dari", "sy": "saya", "aku": "saya",
    "bunda": "ibu", "bun": "ibu", "debay": "bayi", "bumil": "hamil", "dok": "dokter",
    "mgg": "minggu", "bln": "bulan", "thn": "tahun", "kmrn": "kemarin", "bgt": "banget",
    "tp": "tetapi", "tapi": "tetapi", "kalo": "kalau", "kl": "kalau", "krn": "karena",
}

STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "atau", "untuk", "pada", "dengan", "adalah",
    "ini", "itu", "saya", "kamu", "anda", "kita", "mereka", "nya", "ada",
    "tidak", "bisa", "dapat", "akan", "sudah", "belum", "masih", "mau", "ingin",
    "jika", "kalau", "bila", "agar", "supaya", "sebagai", "oleh", "dalam", "saat",
    "kah", "lah", "pun", "saja", "aja", "kok", "dong", "ya", "halo", "dokter",
    "terima", "kasih", "mohon", "tolong", "tanya", "selamat", "pagi", "siang", "sore", "malam",
}

KATA_SAPAAN = {
    "halo", "hallo", "hello", "hai", "hi", "hey", "hei", "helo", "haloo",
    "assalamualaikum", "salam", "permisi", "selamat", "pagi", "siang", "sore", "malam",
}
KATA_TERIMA_KASIH = {"terima", "kasih", "makasih", "thanks", "thank", "tq", "thx", "nuhun"}
KATA_TOPIK = {
    "hamil", "kehamilan", "bumil", "janin", "bayi", "debay", "trimester",
    "kandungan", "rahim", "persalinan", "melahirkan", "lahiran", "kontraksi",
    "keguguran", "mual", "muntah", "ngidam", "usg", "bidan", "dokter", "periksa",
    "folat", "kalsium", "protein", "vitamin", "nutrisi", "gizi", "suplemen", "asi",
    "nifas", "menstruasi", "haid", "telat", "keputihan", "flek", "pendarahan",
    "kram", "pusing", "lemas", "mules", "punggung", "pinggang", "perut", "kembung",
    "bengkak", "insomnia", "sesar", "caesar", "normal", "imunisasi", "vaksin",
    "kb", "promil", "testpack", "obat", "keluhan", "sakit", "nyeri", "gerak", "tendang",
    "berat", "badan", "darah", "tensi", "anemia", "gula", "lambung", "asam", "demam",
    "batuk", "flu", "pilek", "alergi", "kopi", "teh", "susu", "olahraga", "senam",
    "seks", "hubungan", "intim", "skincare", "kafein", "tidur", "stres", "gigi", "kulit",
}
KATA_UMUM = {
    "hari", "bagaimana", "gimana", "gmn", "apa", "kenapa", "mengapa", "siapa",
    "dimana", "dmn", "kapan", "kpn", "berapa", "brp", "sekarang", "besok",
    "kemarin", "tadi", "orang", "bikin", "buat", "tahu", "tau", "bisa", "boleh", "cara",
}

PESAN_AWAL = "Halo! Silakan tanyakan seputar keluhan kehamilan, nutrisi janin, jadwal periksa, atau persalinan."


def stem_id(kata):
    if len(kata) <= 4:
        return kata
    for akhiran in ("kannya", "annya", "nya", "lah", "kah", "kan", "an", "i"):
        if kata.endswith(akhiran) and len(kata) - len(akhiran) >= 4:
            kata = kata[:-len(akhiran)]
            break
    for awalan in ("meng", "meny", "mend", "ment", "mem", "men", "peng", "peny", "pem", "pen", "ber", "ter", "per", "di", "ke", "se"):
        if kata.startswith(awalan) and len(kata) - len(awalan) >= 4:
            kata = kata[len(awalan):]
            break
    return kata


def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"<[^>]+>", " ", teks)
    teks = re.sub(r"http\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)

    tokens = []
    for k in teks.split():
        tokens.extend(SLANG.get(k, k).split())

    hasil = [stem_id(k) for k in tokens if k not in STOPWORDS and len(k) > 1]
    return " ".join(hasil if hasil else tokens)


@st.cache_resource
def load_model(path="chatbot_alodokter_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def cari_jawaban(pertanyaan, model, min_sim=0.25):
    kata_raw = re.sub(r"[^a-z\s]", " ", pertanyaan.lower()).split()
    tambahan = {"ibu", "bunda", "bun", "dok", "bot", "admin", "kak", "min", "apa", "kabar"}

    # cek sapaan dan ucapan terima kasih dulu
    if kata_raw and len(kata_raw) <= 4 and all(k in KATA_SAPAAN or k in tambahan for k in kata_raw):
        if any(k in KATA_SAPAAN for k in kata_raw):
            return {"jawaban": PESAN_AWAL, "tag": "sapaan", "score": 1.0, "dokter": "-", "url": ""}

    if kata_raw and len(kata_raw) <= 4 and any(k in KATA_TERIMA_KASIH for k in kata_raw):
        return {
            "jawaban": "Sama-sama! Semoga sehat selalu ya. Silakan bertanya lagi kalau masih perlu.",
            "tag": "terima_kasih",
            "score": 1.0,
            "dokter": "-",
            "url": "",
        }

    teks_bersih = bersihkan_teks(pertanyaan)
    if not teks_bersih.strip():
        return {
            "jawaban": "Maaf, pertanyaannya belum bisa dipahami. Coba tuliskan keluhan atau topik kehamilan yang ingin ditanyakan.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "url": "",
        }

    vec = model["retrieval_vectorizer"]
    vocab = vec.vocabulary_

    # cek apakah pertanyaan mengandung topik kehamilan/kesehatan
    ada_topik = any(k in KATA_TOPIK for k in kata_raw) or any(k in KATA_TOPIK for k in teks_bersih.split())
    kata_relevan = [k for k in teks_bersih.split() if k in vocab and k not in KATA_UMUM]
    if not kata_relevan or (not ada_topik and len(kata_raw) <= 6):
        return {
            "jawaban": "Maaf, pertanyaan itu di luar topik kehamilan atau belum ada di dataset kami. Coba tanya seputar keluhan, nutrisi janin, USG, atau persalinan.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "url": "",
        }

    q_vec = vec.transform([teks_bersih])
    if q_vec.nnz == 0:
        return {
            "jawaban": "Maaf, informasi terkait belum ditemukan di basis data kami.",
            "tag": "unknown",
            "score": 0.0,
            "dokter": "-",
            "url": "",
        }

    skor = cosine_similarity(q_vec, model["tfidf_matrix"]).flatten()
    idx = int(skor.argmax())
    nilai = float(skor[idx])

    if nilai < min_sim:
        return {
            "jawaban": "Maaf, pertanyaan itu di luar topik kehamilan atau belum ditemukan jawabannya di basis data kami.",
            "tag": "unknown",
            "score": nilai,
            "dokter": "-",
            "url": "",
        }

    return {
        "jawaban": model["answers"][idx],
        "tag": model["tags"][idx],
        "score": nilai,
        "dokter": model["doctors"][idx],
        "url": model["urls"][idx],
    }


def tampilkan_info(meta):
    if not meta:
        return
    tag = meta.get("tag", "-")
    persen = meta.get("score", 0.0) * 100
    dokter = meta.get("dokter", "-")
    url = meta.get("url", "")

    isi = f'<div class="meta-row"><span class="meta-pill">Topik: {tag}</span>'
    isi += f'<span class="meta-pill meta-pill-score">Kemiripan: {persen:.1f}%</span>'
    if dokter and dokter != "-":
        isi += f'<span class="meta-pill meta-pill-doc">{dokter}</span>'
    if url:
        isi += f'<a class="meta-link" href="{url}" target="_blank" rel="noopener">Sumber Alodokter ↗</a>'
    isi += "</div>"
    st.markdown(isi, unsafe_allow_html=True)


model = load_model()
nama_model = model.get("best_clf_name", "Logistic Regression")
jumlah_data = len(model.get("answers", []))

with st.sidebar:
    st.markdown("### 🌿 Kelompok 5 — NLP")
    st.markdown("""
    <div class="sidebar-card">
        <strong>Anggota Kelompok:</strong><br/>
        • Ziyad Ahmad Fauzan (10223103)<br/>
        • Cecep Ihsan Iskandar (10223018)<br/>
        • Jum’atus Sa’adah (10223049)
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sidebar-card">
        <strong>Info Sistem:</strong><br/>
        • Basis data: <strong>{jumlah_data:,}</strong> Q&amp;A kehamilan<br/>
        • Sumber: Alodokter (Hugging Face)<br/>
        • Pembaruan data: Desember 2024<br/>
        • Klasifikasi terbaik: <strong>{nama_model}</strong><br/>
        • Retrieval: TF-IDF + Cosine Similarity
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-card">
        <strong>Catatan Medis:</strong><br/>
        Informasi ini bersifat edukatif dan <em>tidak menggantikan</em> pemeriksaan langsung oleh dokter kandungan.
    </div>
    """, unsafe_allow_html=True)

    if st.button("Hapus Riwayat Percakapan"):
        st.session_state.messages = [{"role": "assistant", "content": PESAN_AWAL, "meta": None}]
        st.rerun()

st.markdown(f"""
<div class="hero-card">
    <div class="hero-badge">Kelompok 5 · Pemrosesan Teks &amp; Suara Bahasa Alami</div>
    <div class="hero-title">Asisten Informasi Kehamilan &amp; Nutrisi Janin</div>
    <p class="hero-subtitle">
        Tanyakan keluhan, asupan nutrisi, jadwal periksa, atau persalinan dalam Bahasa Indonesia.
        Didukung <strong>{jumlah_data:,}</strong> tanya-jawab Alodokter berbasis TF-IDF.
    </p>
</div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": PESAN_AWAL, "meta": None}]

pilihan = None
if len(st.session_state.messages) == 1:
    st.markdown('<div class="quick-label">Coba pertanyaan populer</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Mual dan pusing di trimester 1", use_container_width=True):
            pilihan = "Mual dan pusing di trimester 1"
        if st.button("Kapan harus segera ke dokter?", use_container_width=True):
            pilihan = "Kapan harus segera ke dokter?"
    with c2:
        if st.button("Makanan kaya kalsium untuk janin", use_container_width=True):
            pilihan = "Makanan kaya kalsium untuk janin"
        if st.button("Perut kram saat hamil muda", use_container_width=True):
            pilihan = "Perut kram saat hamil muda"

for msg in st.session_state.messages:
    ikon = "🌿" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=ikon):
        st.markdown(msg["content"])
        tampilkan_info(msg.get("meta"))

input_user = st.chat_input("Ketik pertanyaan seputar kehamilan di sini...")
prompt = input_user or pilihan

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.spinner("Mencari jawaban yang paling sesuai..."):
        hasil = cari_jawaban(prompt, model)

    st.session_state.messages.append({
        "role": "assistant",
        "content": hasil["jawaban"],
        "meta": hasil,
    })
    with st.chat_message("assistant", avatar="🌿"):
        st.markdown(hasil["jawaban"])
        tampilkan_info(hasil)