# ===================================================================
# Aplikasi Streamlit: Klasifikasi Gambar Alat Tulis
# Perbandingan CNN (From Scratch) dan Transfer Learning (MobileNetV2)
# ===================================================================
import os
import re
import json
import time
import html
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# Sembunyikan log TensorFlow yang tidak penting
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from tensorflow import keras

# ------------------------- Konfigurasi halaman -------------------------
IMG_SIZE = (224, 224)          # harus sama dengan ukuran saat training
BATAS_YAKIN = 0.60             # di bawah 60%, tampilkan peringatan
FOLDER = os.path.dirname(os.path.abspath(__file__))
PATH_CNN = os.path.join(FOLDER, "model_cnn.keras")
PATH_TL = os.path.join(FOLDER, "model_transfer.keras")
PATH_KELAS = os.path.join(FOLDER, "class_names.json")
PATH_TABEL = os.path.join(FOLDER, "tabel_perbandingan.csv")
PATH_LOGO = os.path.join(FOLDER, "logo uas.png")    # huruf besar/kecil harus sama dengan nama file

# Ikon tab browser dari logo sendiri; jika file tidak ada, pakai ikon default
try:
    ikon = Image.open(PATH_LOGO)
except Exception:
    ikon = None

# st.set_page_config wajib menjadi perintah Streamlit pertama
st.set_page_config(page_title="Klasifikasi Alat Tulis", page_icon=ikon, layout="wide")

WARNA_CNN = "#B5547A"          # rose untuk CNN
WARNA_TL = "#6B8E23"           # olive untuk Transfer Learning


# ------------------------- Gaya tampilan (CSS) -------------------------
# Palet: pink (#DFA0B8) -> krem (#F1EBD3) -> hijau pastel (#C3D583)
CSS = """
:root {
    --teks: #3b3a30;
    --teks-lembut: #6b6a5a;
    --kartu: rgba(255,255,255,.55);
    --garis: rgba(90,85,60,.16);
}
/* ---- Latar halaman ---- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: linear-gradient(180deg, #dfa0b8 0%, #e9bfca 22%, #f1ebd3 55%, #dfe7b4 78%, #c3d583 100%) !important;
    background-attachment: fixed !important;
    color: var(--teks);
}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stBottom"] {background: transparent !important;}
.block-container {padding-top: 2rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}
/* ---- Teks dasar (dipaksa gelap agar terbaca di mode gelap) ---- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp label, .stApp p, .stApp li,
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] p {
    color: var(--teks) !important;
}
[data-testid="stCaptionContainer"] p {color: var(--teks-lembut) !important;}
/* ---- Banner utama ---- */
.hero {
    background: var(--kartu); border: 1px solid var(--garis);
    border-left: 6px solid #b5547a;
    border-radius: 14px; padding: 28px 32px; margin-bottom: 22px;
}
.hero-title {color: var(--teks) !important; font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 0;}
.hero-sub {color: var(--teks-lembut) !important; font-size: 1rem; margin: 6px 0 16px 0;}
.chip {
    display: inline-block; background: rgba(255,255,255,.65); color: var(--teks);
    padding: 4px 14px; border-radius: 999px; margin: 0 8px 8px 0;
    font-size: .88rem; font-weight: 500; border: 1px solid var(--garis);
    text-transform: capitalize;
}
/* ---- Kartu umum ---- */
.card {
    background: var(--kartu); border: 1px solid var(--garis);
    border-radius: 14px; padding: 22px 24px; margin-bottom: 14px;
}
.card h3 {margin: 0 0 6px 0;}
.empty-state {text-align: center; padding: 44px 24px;}
.step {display: inline-block; margin: 6px 12px; font-size: .95rem; color: var(--teks-lembut);}
/* ---- Kartu hasil prediksi ---- */
.result-card {
    border-radius: 14px; padding: 22px 24px; margin-bottom: 12px;
    background: var(--kartu); border: 1px solid var(--garis);
    border-top: 5px solid var(--aksen);
}
.model-tag {
    display: inline-block; font-size: .74rem; font-weight: 600; letter-spacing: .06em;
    color: #fff !important; background: var(--aksen); padding: 4px 12px; border-radius: 6px;
}
.pred-name {font-size: 1.9rem; font-weight: 700; line-height: 1.15; text-transform: capitalize;
            margin: 14px 0 6px 0; color: var(--teks);}
.badge {
    display: inline-block; padding: 3px 12px; border-radius: 999px;
    font-size: .85rem; font-weight: 600; margin-bottom: 6px;
}
.conf-high {background: rgba(107,142,35,.20); color: #4d6b14;}
.conf-mid  {background: rgba(200,150,40,.22); color: #8a6212;}
.conf-low  {background: rgba(181,84,122,.20); color: #8f3558;}
.meta {font-size: .82rem; color: var(--teks-lembut); margin-top: 10px;}
/* ---- Bar probabilitas ---- */
.bar-row {margin: 11px 0;}
.bar-label {display: flex; justify-content: space-between; font-size: .92rem; margin-bottom: 4px;
            color: var(--teks); text-transform: capitalize;}
.bar-track {background: rgba(90,85,60,.14); border-radius: 999px; height: 9px; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 999px; background: rgba(90,85,60,.35);}
.bar-fill.win {background: var(--aksen);}
/* ---- Banner kesepakatan model ---- */
.banner {border-radius: 10px; padding: 12px 18px; margin: 4px 0 14px 0; font-weight: 500; color: var(--teks);}
.banner.ok   {background: rgba(107,142,35,.16); border: 1px solid rgba(107,142,35,.40);}
.banner.diff {background: rgba(200,150,40,.16); border: 1px solid rgba(200,150,40,.45);}
.banner.win  {background: rgba(181,84,122,.12); border: 1px solid rgba(181,84,122,.35);}
/* ---- Tab dan metrik ---- */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 10px 20px; font-weight: 600;}
.stTabs [data-baseweb="tab"] p {color: var(--teks) !important;}
div[data-testid="stMetric"] {
    background: var(--kartu); border: 1px solid var(--garis);
    border-radius: 10px; padding: 12px 16px;
}
div[data-testid="stMetric"] * {color: var(--teks) !important;}
.judul-model {padding-left: 10px; margin: 18px 0 8px 0;}
"""

# CSS dipadatkan jadi satu baris tanpa komentar/indentasi supaya tidak dibaca sebagai teks atau blok kode
css_satu_baris = " ".join(re.sub(r"/\*.*?\*/", "", CSS, flags=re.S).split())
st.markdown(f"<style>{css_satu_baris}</style>", unsafe_allow_html=True)


# ------------------------- Memuat model dan kelas -------------------------
# cache_resource: model hanya dimuat sekali, bukan setiap kali halaman di-refresh
@st.cache_resource(show_spinner="Memuat model...")
def muat_model(path):
    return keras.models.load_model(path, compile=False)

@st.cache_data
def muat_kelas():
    with open(PATH_KELAS) as f:
        return json.load(f)


# ------------------------- Preprocessing -------------------------
# Fungsi ini SAMA PERSIS dengan yang dipakai di notebook training
def muat_gambar(source, size=IMG_SIZE):
    img = Image.open(source)
    img = ImageOps.exif_transpose(img)      # koreksi orientasi foto HP
    img = img.convert("RGB")                # pastikan 3 kanal warna
    img = img.resize(size)                  # samakan ukuran
    return np.asarray(img, dtype=np.uint8)  # array (224, 224, 3), nilai 0-255


def prediksi(model, arr):
    # Model sudah berisi normalisasi, jadi cukup beri gambar mentah 0-255
    t0 = time.perf_counter()
    prob = model.predict(arr[np.newaxis], verbose=0)[0]
    return prob, (time.perf_counter() - t0) * 1000   # probabilitas, waktu (ms)


# ------------------------- Fungsi tampilan -------------------------
def kartu_hasil(judul, prob, ms, kelas, warna):
    idx = int(np.argmax(prob))
    yakin = float(prob[idx])
    if yakin >= 0.80:   kelas_badge, teks = "conf-high", "Sangat yakin"
    elif yakin >= BATAS_YAKIN: kelas_badge, teks = "conf-mid", "Cukup yakin"
    else:               kelas_badge, teks = "conf-low", "Kurang yakin"

    # Bar probabilitas, diurutkan dari yang tertinggi
    bar = ""
    for nama, p in sorted(zip(kelas, prob), key=lambda x: -x[1]):
        menang = "win" if nama == kelas[idx] else ""
        bar += (f'<div class="bar-row"><div class="bar-label"><span>'
                f'{html.escape(nama)}</span><span><b>{p * 100:.1f}%</b></span></div>'
                f'<div class="bar-track"><div class="bar-fill {menang}" '
                f'style="width:{max(p * 100, 1):.1f}%"></div></div></div>')

    st.markdown(
        f'<div class="result-card" style="--aksen:{warna}">'
        f'<span class="model-tag">{html.escape(judul)}</span>'
        f'<div class="pred-name">{html.escape(kelas[idx])}</div>'
        f'<span class="badge {kelas_badge}">{yakin * 100:.1f}% &middot; {teks}</span>'
        f'{bar}<div class="meta">Waktu prediksi {ms:.0f} ms</div></div>',
        unsafe_allow_html=True)

    if yakin < BATAS_YAKIN:
        st.warning("Model kurang yakin. Objek mungkin bukan salah satu kelas yang dikenali, "
                   "atau fotonya kurang jelas.")
    return idx


# ------------------------- Pengecekan file -------------------------
if not (os.path.exists(PATH_CNN) and os.path.exists(PATH_TL) and os.path.exists(PATH_KELAS)):
    st.error("File model tidak ditemukan. Pastikan model_cnn.keras, model_transfer.keras, "
             "dan class_names.json ada di folder yang sama dengan app.py.")
    st.stop()

kelas = muat_kelas()

# ------------------------- Banner utama -------------------------
chips = "".join(f'<span class="chip">{html.escape(k)}</span>' for k in kelas)
st.markdown(
    f'<div class="hero"><div class="hero-title">Klasifikasi Gambar Alat Tulis</div>'
    f'<div class="hero-sub">Perbandingan akurasi: <b>CNN From Scratch</b> dan '
    f'<b>Transfer Learning (MobileNetV2)</b></div>'
    f'{chips}</div>',
    unsafe_allow_html=True)

tab_prediksi, tab_hasil = st.tabs(["Prediksi Gambar", "Hasil Evaluasi"])

# ---------- Tab 1: Prediksi ----------
with tab_prediksi:
    kiri, kanan = st.columns([1, 2], gap="large")

    with kiri:
        st.markdown("##### Pengaturan")
        pilihan_model = st.radio("Model yang dipakai",
                                 ["Bandingkan keduanya", "CNN From Scratch", "Transfer Learning"])
        sumber = st.radio("Sumber gambar", ["Upload gambar", "Ambil foto dengan kamera"])

        if sumber == "Upload gambar":
            berkas = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"])
        else:
            berkas = st.camera_input("Ambil foto")

    with kanan:
        if berkas is None:
            st.markdown(
                '<div class="card empty-state">'
                '<h3>Belum ada gambar</h3>'
                '<p style="color:#6b6a5a">Upload foto atau ambil gambar lewat kamera untuk melihat hasil prediksi.</p>'
                '<span class="step">1. Pilih model</span><span class="step">2. Masukkan gambar</span>'
                '<span class="step">3. Lihat hasilnya</span></div>',
                unsafe_allow_html=True)
        else:
            arr = muat_gambar(berkas)
            gambar_col, hasil_col = st.columns([1, 3], gap="medium")
            with gambar_col:
                st.image(arr, caption="Masukan (224×224)", width=170)

            with hasil_col:
                if pilihan_model == "Bandingkan keduanya":
                    p1, t1 = prediksi(muat_model(PATH_CNN), arr)
                    p2, t2 = prediksi(muat_model(PATH_TL), arr)
                    i1, i2 = int(np.argmax(p1)), int(np.argmax(p2))
                    if i1 == i2:
                        st.markdown(f'<div class="banner ok">Kedua model sepakat: '
                                    f'<b>{html.escape(kelas[i1])}</b></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="banner diff">Model berbeda pendapat: CNN memilih '
                                    f'<b>{html.escape(kelas[i1])}</b>, Transfer Learning memilih '
                                    f'<b>{html.escape(kelas[i2])}</b></div>', unsafe_allow_html=True)
                    k1, k2 = st.columns(2, gap="medium")
                    with k1: kartu_hasil("CNN FROM SCRATCH", p1, t1, kelas, WARNA_CNN)
                    with k2: kartu_hasil("TRANSFER LEARNING", p2, t2, kelas, WARNA_TL)
                elif pilihan_model == "CNN From Scratch":
                    p, t = prediksi(muat_model(PATH_CNN), arr)
                    kartu_hasil("CNN FROM SCRATCH", p, t, kelas, WARNA_CNN)
                else:
                    p, t = prediksi(muat_model(PATH_TL), arr)
                    kartu_hasil("TRANSFER LEARNING", p, t, kelas, WARNA_TL)

# ---------- Tab 2: Hasil evaluasi ----------
with tab_hasil:
    if not os.path.exists(PATH_TABEL):
        st.info("File tabel_perbandingan.csv tidak ditemukan.")
    else:
        tabel = pd.read_csv(PATH_TABEL).set_index("Metrik")
        metrik_utama = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-Score (macro)"]

        # Pemenang berdasarkan F1-Score
        f1_cnn, f1_tl = tabel.loc["F1-Score (macro)", "CNN"], tabel.loc["F1-Score (macro)", "Transfer Learning"]
        if abs(f1_cnn - f1_tl) < 1e-9:
            pemenang = "Kedua model seimbang pada F1-Score"
        else:
            pemenang = f"Model terbaik (F1-Score): <b>{'Transfer Learning' if f1_tl > f1_cnn else 'CNN From Scratch'}</b>"
        st.markdown(f'<div class="banner win">{pemenang}</div>', unsafe_allow_html=True)

        # Kartu metrik per model
        for nama_model, kolom, warna in [("CNN From Scratch", "CNN", WARNA_CNN),
                                         ("Transfer Learning", "Transfer Learning", WARNA_TL)]:
            st.markdown(f'<h4 class="judul-model" style="border-left:5px solid {warna}">{nama_model}</h4>',
                        unsafe_allow_html=True)
            cols = st.columns(4)
            for c, m in zip(cols, metrik_utama):
                c.metric(m.replace(" (macro)", ""), f"{tabel.loc[m, kolom] * 100:.2f}%")

        # Grafik perbandingan
        st.markdown("##### Perbandingan metrik")
        grafik = tabel.loc[metrik_utama, ["CNN", "Transfer Learning"]].copy()
        grafik.index = [m.replace(" (macro)", "") for m in grafik.index]
        st.bar_chart(grafik, color=[WARNA_CNN, WARNA_TL], stack=False, sort=False)

        # Tabel lengkap
        st.markdown("##### Tabel lengkap")
        def format_nilai(metrik, v):
            if metrik in ("Jumlah Epoch", "Jumlah Parameter"): return f"{int(v):,}"
            if metrik.startswith(("Accuracy", "Precision", "Recall", "F1")): return f"{v:.4f}"
            return f"{v:.1f}"
        tampil = tabel.reset_index().copy()
        for kol in ("CNN", "Transfer Learning"):
            tampil[kol] = [format_nilai(m, v) for m, v in zip(tabel.index, tabel[kol])]
        st.dataframe(tampil, hide_index=True)
        st.caption("Dihitung pada data test (gambar yang tidak dipakai saat training). "
                   "Precision, Recall, dan F1 memakai rata-rata macro.")