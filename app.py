import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Amelia Putri Syahroza",
    page_icon="🌼",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# PATH FILE
# ============================================================

BASE_DIR = Path(__file__).parent.resolve()

MODEL_PATH = BASE_DIR / "model_risiko_v1.joblib"
SCALER_PATH = BASE_DIR / "scaler_risiko_v1.joblib"

# ============================================================
# RENTANG DATA LATIHAN
# ============================================================

SUHU_MIN_TRAIN = 60
SUHU_MAX_TRAIN = 100
GETARAN_MIN_TRAIN = 2
GETARAN_MAX_TRAIN = 10

# ============================================================
# CSS TAMPILAN KUNING KALEM
# ============================================================

st.markdown("""
<style>
    :root {
        --bg-main: #fffdf5;
        --bg-soft: #fff8dc;
        --card: #ffffff;
        --border: #f3e6b3;

        --primary: #d6a93d;
        --primary-dark: #9a6b12;
        --secondary: #f6d77a;
        --accent: #fff3bf;

        --text-main: #3b2f14;
        --text-soft: #7a6428;
        --text-light: #ffffff;

        --green-bg: #ecfdf5;
        --green-text: #166534;

        --yellow-bg: #fff7d6;
        --yellow-text: #7c4a03;

        --red-bg: #fef2f2;
        --red-text: #991b1b;
    }

    html, body, [class*="css"] {
        font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(246, 215, 122, 0.24), transparent 30%),
            radial-gradient(circle at bottom right, rgba(214, 169, 61, 0.12), transparent 34%),
            linear-gradient(180deg, #fffdf5 0%, #fff9e6 50%, #fff3bf 100%);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
    }

    #MainMenu, header, footer {
        visibility: hidden;
    }

    section[data-testid="stSidebar"] {
        display: none;
    }

    .hero {
        background: linear-gradient(135deg, #f6d77a 0%, #e7bb4f 52%, #d6a93d 100%);
        border-radius: 28px;
        padding: 30px 34px;
        color: #ffffff;
        box-shadow: 0 16px 40px rgba(154, 107, 18, 0.18);
        margin-bottom: 18px;
        position: relative;
        overflow: hidden;
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.18);
        right: -60px;
        bottom: -70px;
    }

    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 18px;
        margin-bottom: 18px;
        position: relative;
        z-index: 2;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .brand-icon {
        width: 58px;
        height: 58px;
        min-width: 58px;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.32);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        box-shadow: 0 8px 20px rgba(120, 78, 10, 0.12);
    }

    .brand-title {
        font-size: 23px;
        font-weight: 900;
        line-height: 1.2;
        color: #ffffff;
    }

    .brand-subtitle {
        font-size: 13px;
        margin-top: 4px;
        color: rgba(255, 255, 255, 0.94);
        font-weight: 600;
    }

    .badge {
        background: rgba(255, 255, 255, 0.24);
        border: 1px solid rgba(255, 255, 255, 0.35);
        padding: 10px 16px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 800;
        color: #ffffff;
        white-space: nowrap;
    }

    .hero-title {
        font-size: 31px;
        font-weight: 900;
        line-height: 1.2;
        margin: 0 0 10px 0;
        color: #ffffff;
        position: relative;
        z-index: 2;
    }

    .hero-desc {
        font-size: 15px;
        line-height: 1.75;
        color: rgba(255, 255, 255, 0.96);
        max-width: 860px;
        position: relative;
        z-index: 2;
        margin: 0;
        font-weight: 600;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 18px 20px;
        box-shadow: 0 10px 24px rgba(154, 107, 18, 0.08);
        min-height: 136px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .kpi-label {
        font-size: 12px;
        color: var(--primary-dark);
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 8px;
    }

    .kpi-value {
        font-size: 23px;
        color: var(--text-main);
        font-weight: 900;
        line-height: 1.2;
        margin-bottom: 6px;
    }

    .kpi-desc {
        font-size: 13px;
        color: var(--text-soft);
        line-height: 1.5;
        font-weight: 600;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff !important;
        border: 1px solid var(--border) !important;
        border-radius: 22px !important;
        box-shadow: 0 10px 26px rgba(154, 107, 18, 0.06) !important;
        overflow: hidden !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        padding: 22px !important;
    }

    h1, h2, h3, h4 {
        color: var(--text-main) !important;
        letter-spacing: -0.2px;
    }

    h3 {
        font-size: 22px !important;
        font-weight: 900 !important;
        margin-bottom: 6px !important;
    }

    .section-desc {
        color: var(--text-soft);
        font-size: 14px;
        line-height: 1.65;
        margin-bottom: 16px;
        margin-top: -2px;
        font-weight: 500;
    }

    div[data-testid="stMarkdownContainer"] p {
        color: var(--text-main);
    }

    div[data-testid="stNumberInput"] label {
        color: var(--text-main) !important;
        font-weight: 800 !important;
        font-size: 14px !important;
    }

    div[data-baseweb="input"] {
        border-radius: 14px !important;
        border: 1px solid #ead58f !important;
        background: #ffffff !important;
        min-height: 46px !important;
    }

    div[data-baseweb="input"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 4px rgba(214, 169, 61, 0.16) !important;
    }

    div[data-baseweb="input"] input {
        color: var(--text-main) !important;
        font-size: 15px !important;
        font-weight: 700 !important;
    }

    div.stButton > button {
        width: 100%;
        min-height: 52px;
        border-radius: 15px;
        border: none;
        background: linear-gradient(135deg, #d6a93d, #c28a1a);
        color: #ffffff !important;
        font-size: 15px;
        font-weight: 900;
        box-shadow: 0 12px 24px rgba(154, 107, 18, 0.18);
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
        color: #ffffff !important;
        box-shadow: 0 16px 28px rgba(154, 107, 18, 0.23);
    }

    .status-card {
        border-radius: 16px;
        padding: 14px 15px;
        margin-top: 10px;
        font-size: 14px;
        line-height: 1.6;
        font-weight: 600;
    }

    .status-card b {
        font-weight: 900;
    }

    .status-good {
        background: var(--green-bg);
        border: 1px solid #a7f3d0;
        color: var(--green-text);
    }

    .status-warn {
        background: var(--yellow-bg);
        border: 1px solid #fde68a;
        color: var(--yellow-text);
    }

    .status-danger {
        background: var(--red-bg);
        border: 1px solid #fecaca;
        color: var(--red-text);
    }

    .result-empty {
        background: #fffaf0;
        border: 1.5px dashed #e5c766;
        border-radius: 18px;
        padding: 28px 20px;
        text-align: center;
        color: var(--text-soft);
        font-size: 14px;
        line-height: 1.7;
        font-weight: 600;
        min-height: 150px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        gap: 4px;
    }

    .result-empty b {
        color: var(--text-main);
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 14px 16px;
        box-shadow: 0 8px 18px rgba(154, 107, 18, 0.05);
        min-height: 102px;
    }

    div[data-testid="stMetricLabel"] {
        color: var(--text-soft) !important;
        font-weight: 800 !important;
        font-size: 13px !important;
    }

    div[data-testid="stMetricValue"] {
        color: var(--text-main) !important;
        font-weight: 900 !important;
        font-size: 26px !important;
    }

    .risk-box {
        border-radius: 20px;
        padding: 20px 18px;
        margin-top: 16px;
        margin-bottom: 14px;
        text-align: center;
        font-size: 24px;
        font-weight: 900;
        letter-spacing: -0.3px;
    }

    .risk-low {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }

    .risk-medium {
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
    }

    .risk-high {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }

    .recommendation {
        background: #fff8dc;
        border: 1px solid #f3e6b3;
        color: var(--text-main);
        border-radius: 16px;
        padding: 15px 16px;
        font-size: 14px;
        line-height: 1.65;
        font-weight: 600;
        margin-bottom: 14px;
    }

    .recommendation b {
        color: var(--primary-dark);
        font-weight: 900;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid var(--border);
    }

    .footer-note {
        text-align: center;
        margin-top: 22px;
        color: #7a6428;
        font-size: 12px;
        font-weight: 700;
    }

    @media screen and (max-width: 900px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .hero {
            padding: 24px;
        }

        .hero-top {
            flex-direction: column;
            align-items: flex-start;
        }

        .badge {
            width: 100%;
            text-align: center;
        }

        .hero-title {
            font-size: 26px;
        }

        .brand-title {
            font-size: 20px;
        }

        .risk-box {
            font-size: 22px;
        }
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

# ============================================================
# FUNGSI STATUS INPUT
# ============================================================

def status_input(label, nilai, nilai_min, nilai_max, satuan):
    if nilai < nilai_min:
        return f"""
        <div class="status-card status-warn">
            ⚠️ <b>{label} terlalu rendah</b><br>
            Nilai saat ini: <b>{nilai:.1f} {satuan}</b><br>
            Rentang data latihan: <b>{nilai_min} - {nilai_max} {satuan}</b>
        </div>
        """
    elif nilai > nilai_max:
        return f"""
        <div class="status-card status-danger">
            🚨 <b>{label} terlalu tinggi</b><br>
            Nilai saat ini: <b>{nilai:.1f} {satuan}</b><br>
            Rentang data latihan: <b>{nilai_min} - {nilai_max} {satuan}</b>
        </div>
        """
    else:
        return f"""
        <div class="status-card status-good">
            ✅ <b>{label} sesuai rentang</b><br>
            Nilai saat ini: <b>{nilai:.1f} {satuan}</b><br>
            Rentang data latihan: <b>{nilai_min} - {nilai_max} {satuan}</b>
        </div>
        """

# ============================================================
# FUNGSI KATEGORI RISIKO
# ============================================================

def kategori_risiko(skor):
    if skor < 30:
        return (
            "Risiko Rendah",
            "risk-low",
            "Kondisi mesin masih aman. Tetap lakukan pengecekan rutin agar performa mesin tetap stabil."
        )
    elif skor < 70:
        return (
            "Risiko Sedang",
            "risk-medium",
            "Mesin perlu diperhatikan. Lakukan pengecekan suhu, getaran, pelumasan, dan kondisi operasional."
        )
    else:
        return (
            "Risiko Tinggi",
            "risk-high",
            "Mesin berpotensi mengalami gangguan. Segera lakukan inspeksi teknis, kalibrasi, atau perawatan mesin."
        )

# ============================================================
# CEK FILE MODEL
# ============================================================

if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    st.error(
        f"""
File model atau scaler tidak ditemukan.

Pastikan dua file ini ada dalam folder yang sama dengan app.py:
1. model_risiko_v1.joblib
2. scaler_risiko_v1.joblib

Folder app.py saat ini:
{BASE_DIR}
"""
    )
    st.stop()

try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Model atau scaler gagal dimuat. Detail error: {e}")
    st.stop()

# ============================================================
# SESSION STATE
# ============================================================

if "hasil_terakhir" not in st.session_state:
    st.session_state.hasil_terakhir = None

# ============================================================
# HEADER UTAMA
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-top">
        <div class="brand">
            <div class="brand-icon">⚙️</div>
            <div>
                <div class="brand-title">EGO DIDAN TRIWANDA</div>
                <div class="brand-subtitle">Simulator Risiko Mesin</div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# KPI RINGKAS
# ============================================================

kpi1, kpi2, kpi3 = st.columns(3, gap="medium")

with kpi1:
    st.markdown("""
    <div class="kpi-card">
        <div>
            <div class="kpi-label">Status Sistem</div>
            <div class="kpi-value">Siap Digunakan</div>
        </div>
        <div class="kpi-desc">Model dan scaler berhasil dimuat.</div>
    </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown(f"""
    <div class="kpi-card">
        <div>
            <div class="kpi-label">Rentang Suhu Normal</div>
            <div class="kpi-value">{SUHU_MIN_TRAIN} - {SUHU_MAX_TRAIN} °C</div>
        </div>
        <div class="kpi-desc">Acuan suhu berdasarkan data latihan model.</div>
    </div>
    """, unsafe_allow_html=True)

with kpi3:
    st.markdown(f"""
    <div class="kpi-card">
        <div>
            <div class="kpi-label">Rentang Getaran Normal</div>
            <div class="kpi-value">{GETARAN_MIN_TRAIN} - {GETARAN_MAX_TRAIN} mm/s</div>
        </div>
        <div class="kpi-desc">Acuan getaran berdasarkan data latihan model.</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ============================================================
# LAYOUT UTAMA
# ============================================================

left, right = st.columns([1, 1.08], gap="large")

# ============================================================
# PANEL INPUT
# ============================================================

with left:
    with st.container(border=True):
        st.subheader("Input Kondisi Mesin")
        st.markdown(
            '<div class="section-desc">Isi nilai suhu dan getaran sesuai kondisi mesin yang ingin diuji.</div>',
            unsafe_allow_html=True
        )

        suhu_input = st.number_input(
            "Suhu Mesin (°C)",
            min_value=0.0,
            max_value=300.0,
            value=85.0,
            step=1.0,
            help="Masukkan suhu mesin dalam satuan derajat Celsius."
        )

        getaran_input = st.number_input(
            "Getaran Mesin (mm/s)",
            min_value=0.0,
            max_value=100.0,
            value=7.0,
            step=0.5,
            help="Masukkan getaran mesin dalam satuan mm/s."
        )

        prediksi_btn = st.button("Prediksi Risiko Mesin")

    st.write("")

    with st.container(border=True):
        st.subheader("Monitoring Input")
        st.markdown(
            '<div class="section-desc">Status berikut menunjukkan apakah nilai input masih berada dalam rentang data latihan model.</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            status_input("Suhu Mesin", suhu_input, SUHU_MIN_TRAIN, SUHU_MAX_TRAIN, "°C"),
            unsafe_allow_html=True
        )

        st.markdown(
            status_input("Getaran Mesin", getaran_input, GETARAN_MIN_TRAIN, GETARAN_MAX_TRAIN, "mm/s"),
            unsafe_allow_html=True
        )

# ============================================================
# PROSES PREDIKSI
# ============================================================

if prediksi_btn:
    try:
        data_baru = np.array([[suhu_input, getaran_input]])
        data_baru_scaled = scaler.transform(data_baru)
        hasil_prediksi = model.predict(data_baru_scaled)
        skor_risiko = float(np.ravel(hasil_prediksi)[0])

        kategori, risk_class, rekomendasi = kategori_risiko(skor_risiko)

        st.session_state.hasil_terakhir = {
            "suhu": suhu_input,
            "getaran": getaran_input,
            "skor": skor_risiko,
            "kategori": kategori,
            "risk_class": risk_class,
            "rekomendasi": rekomendasi
        }

    except Exception as e:
        st.error(f"Prediksi gagal diproses. Detail error: {e}")

# ============================================================
# PANEL HASIL
# ============================================================

with right:
    with st.container(border=True):
        st.subheader("Hasil Prediksi Risiko")
        st.markdown(
            '<div class="section-desc">Hasil prediksi akan tampil setelah tombol prediksi ditekan.</div>',
            unsafe_allow_html=True
        )

        if st.session_state.hasil_terakhir is None:
            st.markdown("""
            <div class="result-empty">
                <b>Belum ada hasil prediksi</b>
                <span>Masukkan suhu dan getaran mesin, lalu klik tombol <b>Prediksi Risiko Mesin</b>.</span>
            </div>
            """, unsafe_allow_html=True)

        else:
            hasil = st.session_state.hasil_terakhir

            m1, m2 = st.columns(2, gap="medium")

            with m1:
                st.metric("Skor Risiko", f"{hasil['skor']:.2f}")

            with m2:
                st.metric("Kategori", hasil["kategori"])

            progress_value = int(max(0, min(100, hasil["skor"])))
            st.progress(progress_value)

            st.markdown(f"""
            <div class="risk-box {hasil['risk_class']}">
                {hasil['kategori']}
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="recommendation">
                <b>Rekomendasi:</b><br>
                {hasil['rekomendasi']}
            </div>
            """, unsafe_allow_html=True)

            hasil_df = pd.DataFrame({
                "Parameter": [
                    "Suhu Mesin",
                    "Getaran Mesin",
                    "Skor Risiko",
                    "Kategori Risiko"
                ],
                "Nilai": [
                    f"{hasil['suhu']:.1f} °C",
                    f"{hasil['getaran']:.1f} mm/s",
                    f"{hasil['skor']:.2f}",
                    hasil["kategori"]
                ]
            })

            st.dataframe(
                hasil_df,
                use_container_width=True,
                hide_index=True
            )

# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer-note">
    Amelia Putri Syahroza • Simulator Risiko Mesin • Machine Learning Dashboard
</div>
""", unsafe_allow_html=True)