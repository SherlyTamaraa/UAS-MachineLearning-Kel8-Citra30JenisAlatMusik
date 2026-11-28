from pathlib import Path
from datetime import datetime
import io
import base64
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


# =========================================================
# 1. PAGE CONFIG & DESIGN SYSTEM
# =========================================================
st.set_page_config(
    page_title="Sonora | Instrument Classifier",
    page_icon="🎼",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

CNN_PATH = MODELS_DIR / "cnn_model.keras"
SVM_PATH = MODELS_DIR / "svm_hog_model.joblib"
RF_PATH = MODELS_DIR / "random_forest_hog_model.joblib"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

CNN_IMAGE_SIZE = (224, 224)
HOG_IMAGE_SIZE = (128, 128)
CELL_SIZE = 8
NUM_BINS = 9
EPSILON = 1e-6


def make_history_thumbnail(image_bytes, size=(100, 100)):
    """Buat thumbnail persegi yang proporsional tanpa melebihi batas kotak."""
    with Image.open(io.BytesIO(image_bytes)) as source:
        source_rgb = source.convert("RGB")
        contained = ImageOps.contain(
            source_rgb,
            size,
            method=Image.Resampling.LANCZOS,
        )
        canvas = Image.new("RGB", size, "#FFFFFF")
        offset = ((size[0] - contained.width) // 2, (size[1] - contained.height) // 2)
        canvas.paste(contained, offset)
        buffer = io.BytesIO()
        canvas.save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()


st.markdown(r'''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  color-scheme: light;
  --bg:#F7F7F8; --surface:#FFFFFF; --ink:#202124; --muted:#747780;
  --accent:#914454; --accent-dark:#733443; --accent-soft:#F7EDF0;
  --line:#E9E9EC; --sidebar:#FFFFFF;
}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family:'DM Sans',sans-serif !important; color:var(--ink) !important;
}
.stApp, [data-testid="stAppViewContainer"] { background:var(--bg) !important; }
[data-testid="stHeader"] { height: 3.1rem !important; background: #F7F7F8 !important; }
[data-testid="stToolbar"] { top: .35rem !important; }

/* Hanya ubah warna simbol panah sidebar; tombol tetap transparan */
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* Sidebar tertutup: simbol panah burgundy */
[data-testid="stSidebarCollapsedControl"] button {
  color: #713044 !important;
}
[data-testid="stSidebarCollapsedControl"] button svg,
[data-testid="stSidebarCollapsedControl"] button svg *,
[data-testid="stSidebarCollapsedControl"] button [data-testid="stIcon"],
[data-testid="stSidebarCollapsedControl"] button span {
  color: #713044 !important;
  fill: #713044 !important;
  stroke: #713044 !important;
  opacity: 1 !important;
}

/* Sidebar terbuka: simbol panah krem */
[data-testid="stSidebarCollapseButton"] button {
  color: #F8EEE5 !important;
}
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapseButton"] button svg *,
[data-testid="stSidebarCollapseButton"] button [data-testid="stIcon"],
[data-testid="stSidebarCollapseButton"] button span {
  color: #F8EEE5 !important;
  fill: #F8EEE5 !important;
  stroke: #F8EEE5 !important;
  opacity: 1 !important;
}

/* Hover tidak mengubah background tombol */
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.block-container, [data-testid="stAppViewBlockContainer"] {
  max-width:1320px; padding:3.2rem 2.4rem 4rem !important;
}
h1,h2,h3,h4,p,span,label { text-wrap:pretty; }
h1,h2,h3,h4 { color:var(--ink) !important; font-family:'Manrope','DM Sans',sans-serif !important; letter-spacing:-.035em; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color:#454851 !important; line-height:1.7; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:#626671 !important; }

/* Sidebar brand and navigation */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background:#713044 !important;
  color:#F8EEE5 !important;
  border-right:1px solid #5D2638 !important;
}
[data-testid="stSidebar"] .block-container {
  background:#713044 !important;
  padding:1.8rem 1.1rem 1.5rem !important;
}
.brand-lockup { display:flex; align-items:center; gap:12px; padding:.3rem .3rem 1.5rem; }
.brand-mark {
  width:42px; height:42px; display:flex; align-items:center; justify-content:center;
  border-radius:13px; color:#713044 !important; background:#F8EEE5 !important;
  font-family:'Manrope',sans-serif; font-weight:800; font-size:1.1rem;
  box-shadow:0 5px 18px rgba(35, 8, 17, .22);
}
.brand-name { color:#FFF8F2 !important; font-family:'Manrope',sans-serif; font-size:1.24rem; font-weight:800; letter-spacing:-.04em; }
.brand-subtitle { color:#E8D4D9 !important; font-size:.72rem; margin-top:2px; }
.sidebar-label { color:#E8C7D0 !important; font-size:.66rem; font-weight:800; letter-spacing:.16em; padding:.7rem .55rem .65rem; }
.sidebar-bottom { margin:2rem .25rem 0; padding:1.1rem .6rem; border-top:1px solid rgba(248,238,229,.25) !important; }
.sidebar-stat { display:flex; align-items:center; gap:9px; color:#F8EEE5 !important; font-size:.77rem; margin:.55rem 0; }
.stat-dot { width:7px; height:7px; border-radius:50%; background:#E6AAB9 !important; display:inline-block; }
.sidebar-note { color:#D9B9C2 !important; font-size:.59rem; line-height:1.8; letter-spacing:.12em; margin-top:1rem; }

[data-testid="stSidebar"] div.stButton {
  width:100% !important;
  margin:.38rem 0 !important;
}
[data-testid="stSidebar"] div.stButton > button {
  width:100% !important;
  min-height:48px !important;
  justify-content:flex-start !important;
  text-align:left !important;
  padding:0 16px !important;
  border-radius:11px !important;
  font-family:'DM Sans',sans-serif !important;
  font-size:.9rem !important;
  font-weight:700 !important;
  letter-spacing:.01em !important;
  box-shadow:none !important;
  transition:background .18s ease, transform .18s ease !important;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
  background:#A45C70 !important;
  border:1px solid #C08091 !important;
  color:#FFF9F3 !important;
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
  background:#824052 !important;
  border:1px solid #96586A !important;
  color:#FFF4EA !important;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] *,
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] * {
  color:#FFF4EA !important;
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
  background:#965368 !important;
  border-color:#C08091 !important;
  transform:translateX(2px);
}
[data-testid="stSidebar"] div.stButton > button:focus:not(:active) {
  outline:2px solid #E8C7D0 !important;
  outline-offset:2px !important;
}

/* Hero */
.hero {
  position:relative; overflow:hidden; border-radius:22px;
  background:linear-gradient(115deg,#F1E6E8 0%,#F9F6F6 52%,#E9D8DD 100%);
  border:1px solid #EADDE0; padding:2.6rem 2.8rem; margin:.2rem 0 1.5rem;
  box-shadow:0 8px 28px rgba(45,34,38,.035);
}
.hero:after {
  content:"♫"; position:absolute; right:3rem; bottom:-3.1rem;
  color:rgba(145,68,84,.075); font-family:Georgia,serif;
  font-size:12rem; line-height:1; pointer-events:none;
}
.eyebrow { color:#873D50 !important; font-size:.66rem; font-weight:800; letter-spacing:.16em; }
.hero-title {
  color:#252229 !important; font-family:'Manrope',sans-serif !important;
  font-size:clamp(2.1rem,3.7vw,3.15rem); font-weight:800;
  line-height:1.13; letter-spacing:-.055em; max-width:790px; margin:.75rem 0 .8rem;
}
.hero-copy { color:#51484C !important; font-size:.98rem; line-height:1.75; max-width:650px; }
.section-title { color:#25262C !important; font-family:'Manrope',sans-serif !important; font-size:1.55rem; font-weight:800; letter-spacing:-.04em; }

/* Surfaces, metrics and cards */
div[data-testid="stMetric"] {
  background:#fff !important; border:1px solid var(--line) !important;
  border-radius:16px !important; padding:1.05rem 1.2rem !important;
  box-shadow:0 3px 12px rgba(20,20,30,.025);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { color:#555A65 !important; font-weight:600 !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
  color:#873D50 !important; font-family:'Manrope',sans-serif !important; font-weight:800 !important;
}
.soft-card,.result-card {
  background:#fff !important; border:1px solid var(--line); border-radius:16px;
  padding:1.25rem; min-height:160px; height:100%;
  box-shadow:0 3px 12px rgba(20,20,30,.025); transition:all .18s ease;
}
.soft-card:hover,.result-card:hover { transform:translateY(-2px); box-shadow:0 10px 22px rgba(20,20,30,.06); }
.soft-card h3 { color:#25262C !important; font-family:'Manrope',sans-serif !important; font-size:1rem; font-weight:800; letter-spacing:-.02em; }
.soft-card p { color:#555A64 !important; font-size:.88rem; line-height:1.65; }
.result-name { color:#793847 !important; font-family:'Manrope',sans-serif !important; font-size:1.4rem; font-weight:800; }
.pill { display:inline-block; padding:.3rem .65rem; border-radius:999px; background:var(--accent-soft); color:#793847 !important; font-size:.72rem; font-weight:700; }
.caption-muted { color:#555A64 !important; font-size:.88rem; line-height:1.65; }
hr { border-color:var(--line) !important; }
div.stButton > button {
  background:var(--accent) !important; color:#fff !important; border:1px solid var(--accent) !important;
  border-radius:10px !important; padding:.65rem 1.05rem !important; font-weight:700 !important;
  box-shadow:0 4px 10px rgba(145,68,84,.13); transition:all .18s ease;
}
div.stButton > button * { color: inherit !important; }
div.stButton > button:hover { background:var(--accent-dark) !important; border-color:var(--accent-dark) !important; transform:translateY(-1px); }

/* File uploader */
[data-testid="stFileUploader"] section {
  background:#fff !important; border:1.5px dashed #D8C4C9 !important; border-radius:15px !important;
}
[data-testid="stFileUploader"] section:hover { border-color:var(--accent) !important; }
[data-testid="stFileUploader"] section *,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small { color:#454851 !important; }
[data-testid="stFileUploader"] section button,
[data-testid="stFileUploader"] section button[kind],
[data-testid="stFileUploader"] section [data-testid="stBaseButton-secondary"] {
  background:#873D50 !important;
  background-color:#873D50 !important;
  color:#F8EEE9 !important;
  border:1px solid #873D50 !important;
  opacity:1 !important;
}
[data-testid="stFileUploader"] section button *,
[data-testid="stFileUploader"] section button p,
[data-testid="stFileUploader"] section button span,
[data-testid="stFileUploader"] section button svg {
  color:#F8EEE9 !important;
  fill:#F8EEE9 !important;
  stroke:#F8EEE9 !important;
  opacity:1 !important;
}
[data-testid="stFileUploader"] section button:hover {
  background:#713044 !important;
  background-color:#713044 !important;
  border-color:#713044 !important;
}

/* Uploaded file chip: burgundy background, cream filename/size */
[data-testid="stFileUploader"] [data-testid*="stFileUploaderFile"],
[data-testid*="stFileUploaderFile"] {
  background:#713044 !important;
  background-color:#713044 !important;
  border:1px solid #713044 !important;
  border-radius:11px !important;
  color:#FFF4EA !important;
  box-shadow:none !important;
}
[data-testid="stFileUploader"] [data-testid*="stFileUploaderFile"] *,
[data-testid*="stFileUploaderFile"] * {
  color:#FFF4EA !important;
  -webkit-text-fill-color:#FFF4EA !important;
  opacity:1 !important;
}
[data-testid="stFileUploader"] [data-testid*="stFileUploaderFile"] button,
[data-testid*="stFileUploaderFile"] button {
  background:#FFF4EA !important;
  background-color:#FFF4EA !important;
  border:1px solid #E8C7D0 !important;
  color:#713044 !important;
  -webkit-text-fill-color:#713044 !important;
  border-radius:50% !important;
}
[data-testid="stFileUploader"] [data-testid*="stFileUploaderFile"] button *,
[data-testid*="stFileUploaderFile"] button * {
  color:#713044 !important;
  -webkit-text-fill-color:#713044 !important;
  fill:#713044 !important;
  stroke:#713044 !important;
}

/* Tooltip */
[data-testid="stTooltipIcon"],
[data-testid="stTooltipIcon"] button,
button[data-testid="stTooltipIcon"] {
  background:transparent !important;
  color:#77717A !important;
  border:0 !important;
  box-shadow:none !important;
}
[data-testid="stTooltipIcon"] svg,
button[data-testid="stTooltipIcon"] svg {
  color:#77717A !important;
  fill:none !important;
  stroke:#77717A !important;
}
[data-testid="stTooltipContent"],
[data-baseweb="tooltip"],
[data-baseweb="popover"] [role="tooltip"] {
  background:#FFF8F1 !important;
  color:#542B3A !important;
  border:1px solid #E7CCD3 !important;
  border-radius:10px !important;
  box-shadow:0 5px 18px rgba(50, 20, 30, .14) !important;
}
[data-testid="stTooltipContent"] *,
[data-baseweb="tooltip"] *,
[data-baseweb="popover"] [role="tooltip"] * {
  color:#542B3A !important;
  opacity:1 !important;
}

/* Expander, progress, alerts */
div[data-testid="stExpander"] {
  background:#FFFFFF !important;
  border:1px solid #E6DDE0 !important;
  border-radius:13px !important;
  overflow:hidden !important;
}
div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary:hover {
  background:#FFFFFF !important;
  color:#29252A !important;
}
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span,
div[data-testid="stExpander"] summary svg {
  color:#633143 !important;
  fill:#633143 !important;
  opacity:1 !important;
}
div[data-testid="stExpander"] [data-testid="stExpanderDetails"],
div[data-testid="stExpander"] .streamlit-expanderContent {
  background:#FFFFFF !important;
  color:#34323A !important;
}
div[data-testid="stProgress"] > div > div { background:#EDE5E7 !important; }
div[data-testid="stProgress"] [data-testid="stProgressBar"] { background:#914454 !important; }
[data-testid="stAlert"] { border-radius:12px !important; }
[data-testid="stAlert"][data-baseweb="notification"] {
  background:#F7ECEF !important;
  border:1px solid #E8CBD3 !important;
}
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
  color:#492B35 !important;
}

.prediction-placeholder {
  width:100%; box-sizing:border-box; display:flex; align-items:center; gap:12px;
  min-height:76px; padding:18px 22px; margin:12px 0 8px; border-radius:12px;
  background:#F7ECEF !important; border:1px solid #E8CBD3 !important; color:#492B35 !important;
  font-size:15px; font-weight:500; line-height:1.6;
}
.prediction-placeholder span, .prediction-placeholder strong { color:#492B35 !important; }
.prediction-placeholder .placeholder-icon { color:#873D50 !important; font-size:20px; flex:0 0 auto; }

.notice-card {
  border-radius:12px; padding:1rem 1.15rem; margin:.6rem 0;
  background:#F7EFF1; border:1px solid #E8D5DA; color:#56313D;
  line-height:1.65; font-size:.9rem;
}
.notice-card strong { color:#492532 !important; }

.evaluation-table-wrap {
  overflow-x:auto; border:1px solid #E8E1E3; border-radius:13px;
  background:#FFFFFF; margin:.6rem 0 1.25rem;
}
.evaluation-table { width:100%; border-collapse:collapse; color:#34323A; font-size:.9rem; }
.evaluation-table th {
  background:#F5ECEF; color:#633143; text-align:left; font-weight:800;
  padding:13px 15px; border-bottom:1px solid #E8DDE0;
}
.evaluation-table td {
  background:#FFFFFF; color:#34323A; padding:13px 15px;
  border-bottom:1px solid #F0EAEC;
}
.evaluation-table tr:last-child td { border-bottom:0; }
.evaluation-table td:not(:first-child) { text-align:right; font-variant-numeric:tabular-nums; }

/* Preview frame with fixed height and contained image */
[data-testid="stImage"] {
  height:410px !important;
  min-height:410px !important;
  max-height:410px !important;
  width:100% !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  overflow:hidden !important;
  background:#FFFFFF !important;
  border-radius:12px !important;
}
[data-testid="stImage"] img {
  width:100% !important;
  height:390px !important;
  max-height:390px !important;
  object-fit:contain !important;
  object-position:center !important;
}

/* Card container & History thumbnail — terkunci rapi di dalam garis kotak */
[data-testid="stVerticalBlockBorderWrapper"] {
  background:#FFFFFF !important;
  border:1px solid #E5E3E5 !important;
  border-radius:16px !important;
  padding:14px 18px !important;
  overflow:hidden !important;
  box-sizing:border-box !important;
  box-shadow:0 4px 16px rgba(25,25,35,.035) !important;
}
.history-result-label {
  color:#8B3A4A;
  font-size:0.68rem;
  font-weight:800;
  letter-spacing:0.16em;
  margin-bottom:0.45rem;
}
.history-thumb-frame {
  width:100px !important;
  height:100px !important;
  min-width:100px !important;
  max-width:100px !important;
  min-height:100px !important;
  max-height:100px !important;
  aspect-ratio:1 / 1 !important;
  overflow:hidden !important;
  display:flex !important;
  align-items:center !important;
  justify-content:center !important;
  box-sizing:border-box !important;
  border-radius:12px !important;
  border:1px solid #EFEAEC !important;
  background:#FFFFFF !important;
  padding:4px !important;
  margin:0 !important;
}
.history-thumb-frame img {
  display:block !important;
  width:100% !important;
  height:100% !important;
  max-width:100% !important;
  max-height:100% !important;
  object-fit:contain !important;
  object-position:center !important;
  border-radius:8px !important;
  margin:0 !important;
  padding:0 !important;
}
.history-image-placeholder {
  background:#F3E9E9 !important;
  color:#754052 !important;
  font-size:0.78rem;
  text-align:center;
  line-height:1.3 !important;
}
.footer { color:#777B84 !important; font-size:.74rem; text-align:center; padding-top:2rem; }

@media (max-width: 900px) {
  .block-container, [data-testid="stAppViewBlockContainer"] { padding:1.3rem 1rem 3rem !important; }
  .hero { padding:1.8rem 1.5rem; }
  .hero-title { font-size:2.1rem; }
}
</style>
''', unsafe_allow_html=True)


# =========================================================
# 2. LOAD MODELS
# =========================================================
@st.cache_resource
def load_models():
    required = [CNN_PATH, SVM_PATH, RF_PATH, CLASS_NAMES_PATH]
    missing = [p.name for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("File berikut belum ditemukan di folder models: " + ", ".join(missing))

    cnn = tf.keras.models.load_model(CNN_PATH)
    svm = joblib.load(SVM_PATH)
    rf = joblib.load(RF_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        names = json.load(f)

    if not isinstance(names, list) or len(names) != 30:
        raise ValueError("class_names.json harus berisi daftar 30 kelas.")
    return cnn, svm, rf, names


# =========================================================
# 3. PREPROCESSING — KEEP CONSISTENT WITH TRAINING
# =========================================================
def preprocess_for_cnn(image):
    arr = tf.keras.utils.img_to_array(image.convert("RGB"))
    arr = tf.image.resize(arr, CNN_IMAGE_SIZE)
    return tf.expand_dims(arr, axis=0)


def compute_hog(gray_image):
    image = cv2.resize(gray_image, HOG_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32)

    gx = np.zeros_like(image)
    gy = np.zeros_like(image)
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]

    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    orientation = np.degrees(np.arctan2(gy, gx)) % 180.0

    cells_y = image.shape[0] // CELL_SIZE
    cells_x = image.shape[1] // CELL_SIZE
    histograms = np.zeros((cells_y, cells_x, NUM_BINS), dtype=np.float32)

    bin_width = 180.0 / NUM_BINS
    bin_position = orientation / bin_width
    lower_bin = np.floor(bin_position).astype(np.int32) % NUM_BINS
    upper_bin = (lower_bin + 1) % NUM_BINS
    upper_weight = bin_position - np.floor(bin_position)
    lower_weight = 1.0 - upper_weight

    for cy in range(cells_y):
        for cx in range(cells_x):
            ys = slice(cy * CELL_SIZE, (cy + 1) * CELL_SIZE)
            xs = slice(cx * CELL_SIZE, (cx + 1) * CELL_SIZE)
            mag = magnitude[ys, xs].ravel()
            low = lower_bin[ys, xs].ravel()
            high = upper_bin[ys, xs].ravel()
            low_w = lower_weight[ys, xs].ravel()
            high_w = upper_weight[ys, xs].ravel()
            histograms[cy, cx] = (
                np.bincount(low, weights=mag * low_w, minlength=NUM_BINS)
                + np.bincount(high, weights=mag * high_w, minlength=NUM_BINS)
            )

    features = []
    for by in range(cells_y - 1):
        for bx in range(cells_x - 1):
            block = histograms[by:by + 2, bx:bx + 2, :].ravel()
            block = block / np.sqrt(np.sum(block ** 2) + EPSILON ** 2)
            features.extend(block)
    return np.asarray(features, dtype=np.float32)


def preprocess_for_hog(uploaded_bytes):
    encoded = np.frombuffer(uploaded_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return compute_hog(gray).reshape(1, -1)


def class_name(index, names):
    index = int(index)
    return names[index] if 0 <= index < len(names) else f"Unknown ({index})"


# =========================================================
# 4. PREDICTION
# =========================================================
def top_items(scores, names, count=3):
    indices = np.argsort(scores)[::-1][:count]
    return [(names[int(i)], float(scores[int(i)])) for i in indices]


def predict_all(image, image_bytes, cnn, svm, rf, names):
    cnn_scores = np.asarray(cnn.predict(preprocess_for_cnn(image), verbose=0)[0])
    cnn_index = int(np.argmax(cnn_scores))

    hog = preprocess_for_hog(image_bytes)
    svm_index = int(svm.predict(hog)[0])

    rf_index = int(rf.predict(hog)[0])
    rf_scores = np.asarray(rf.predict_proba(hog)[0])
    rf_classes = [int(x) for x in rf.classes_]
    rf_score_map = dict(zip(rf_classes, rf_scores))
    rf_score = float(rf_score_map.get(rf_index, 0.0))

    return [
        {
            "model": "CNN",
            "prediction": class_name(cnn_index, names),
            "score": float(cnn_scores[cnn_index]),
            "score_label": "Softmax score",
            "top": top_items(cnn_scores, names),
        },
        {
            "model": "SVM",
            "prediction": class_name(svm_index, names),
            "score": None,
            "score_label": "Tidak tersedia",
            "top": [],
        },
        {
            "model": "Random Forest",
            "prediction": class_name(rf_index, names),
            "score": rf_score,
            "score_label": "Proporsi voting",
            "top": top_items(rf_scores, names) if len(rf_scores) == len(names) else [],
        },
    ]


# =========================================================
# 5. REUSABLE UI
# =========================================================
def section_heading(eyebrow, title, description=None):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<div class="caption-muted">{description}</div>', unsafe_allow_html=True)


def render_result_card(result):
    score_text = (
        f"{result['score'] * 100:.2f}%"
        if result["score"] is not None
        else "N/A"
    )
    st.markdown(
        f"""
        <div class="result-card">
            <div class="eyebrow">{result['model']}</div>
            <div class="result-name">{result['prediction']}</div>
            <div class="caption-muted">{result['score_label']}: <b>{score_text}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if result["top"]:
        st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
        with st.expander(f"Top 3 kelas — {result['model']}"):
            for label, value in result["top"]:
                st.write(f"**{label}** · {value * 100:.2f}%")
                st.progress(min(max(value, 0.0), 1.0))


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================
if "page" not in st.session_state:
    st.session_state["page"] = "Beranda"

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">S</div>
            <div>
                <div class="brand-name">Sonora</div>
                <div class="brand-subtitle">Musical Instrument Classifier</div>
            </div>
        </div>
        <div class="sidebar-label">NAVIGATION</div>
        """,
        unsafe_allow_html=True,
    )

    navigation_items = [
        ("Home", "⌂"),
        ("Klasifikasi", "✦"),
        ("Evaluasi Model", "▤"),
        ("About", "ⓘ"),
    ]

    for label, symbol in navigation_items:
        is_active = st.session_state["page"] == label
        if st.button(
            f"{symbol}   {label}",
            key=f"nav_{label.lower().replace(' ', '_')}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["page"] = label
            st.rerun()

    page = st.session_state["page"]

    st.markdown(
        """
        <div class="sidebar-bottom">
            <div class="sidebar-stat"><span class="stat-dot"></span><span>30 instrument classes</span></div>
            <div class="sidebar-stat"><span class="stat-dot"></span><span>3 machine learning models</span></div>
            <div class="sidebar-note">UAS MACHINE LEARNING TIB25 · 2026<br>Sherly Tamara - 535250068<br>Josephine Asnat - 535250072</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 7. LOAD MODELS
# =========================================================
try:
    cnn_model, svm_model, rf_model, class_names = load_models()
    models_ready = True
except Exception as exc:
    models_ready = False
    load_error = str(exc)


# =========================================================
# 8. PAGES
# =========================================================
if page == "Beranda":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">EXPLORE THE SOUND OF INSTRUMENTS</div>
            <div class="hero-title">Every instrument has<br>a story. Let AI recognize it.</div>
            <div class="hero-copy">
                Unggah gambar alat musik dan lihat bagaimana tiga algoritma
                machine learning mengenali instrumen melalui karakteristik visualnya.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    with a:
        st.metric("Jumlah kelas", "30")
    with b:
        st.metric("Algoritma", "3")
    with c:
        st.metric("Model utama", "CNN")

    section_heading("THE CLASSIFIERS", "Tiga pendekatan, satu tujuan", "Setiap algoritma memiliki cara berbeda dalam mengenali gambar.")
    cols = st.columns(3)
    model_info = [
        ("01", "Convolutional Neural Network", "Mempelajari pola visual gambar melalui lapisan konvolusi."),
        ("02", "Support Vector Machine", "Mengklasifikasikan fitur bentuk dan tepi menggunakan HOG."),
        ("03", "Random Forest", "Menggabungkan keputusan banyak pohon untuk menentukan kelas."),
    ]
    for col, (num, title, desc) in zip(cols, model_info):
        with col:
            st.markdown(
                f'<div class="soft-card"><div class="eyebrow">{num} / MODEL</div>'
                f'<h3>{title}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    if st.button("Mulai klasifikasi →", use_container_width=False):
        st.session_state["page"] = "Klasifikasi"
        st.rerun()

elif page == "Klasifikasi":
    section_heading("IMAGE RECOGNITION", "Klasifikasi alat musik", "Unggah satu gambar yang menampilkan alat musik dengan jelas.")
    if not models_ready:
        st.error(f"Model gagal dimuat: {load_error}")
        st.info("Periksa file model di folder models.")
        st.stop()

    uploaded = st.file_uploader(
        "Pilih gambar",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Format yang didukung: JPG, JPEG, PNG, BMP, dan WEBP.",
    )

    if uploaded:
        image_bytes = uploaded.getvalue()
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            left, right = st.columns([1.05, 1], gap="large")
            with left:
                st.markdown('<div class="eyebrow">IMAGE PREVIEW</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    preview = ImageOps.contain(image, (620, 420), method=Image.Resampling.LANCZOS)
                    canvas = Image.new("RGB", (620, 420), "#F7F7F8")
                    canvas.paste(preview, ((620 - preview.width) // 2, (420 - preview.height) // 2))
                    st.image(canvas, use_container_width=True)
            with right:
                st.markdown('<div class="eyebrow">IMAGE DETAILS</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="soft-card">'
                    f'<p><b>File</b><br>{uploaded.name}</p>'
                    f'<p><b>Dimensions</b><br>{image.width} × {image.height} px</p>'
                    f'<p><b>Color mode</b><br>RGB</p></div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                run_prediction = st.button("✦  Analisis gambar", use_container_width=True)

            if run_prediction:
                with st.spinner("Sedang menganalisis gambar dengan tiga model..."):
                    results = predict_all(image, image_bytes, cnn_model, svm_model, rf_model, class_names)
                st.session_state["last_results"] = results
                st.session_state["last_filename"] = uploaded.name

                history_item = {
                    "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
                    "timestamp": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
                    "filename": uploaded.name,
                    "image_bytes": image_bytes,
                    "thumbnail_bytes": make_history_thumbnail(image_bytes),
                    "results": results,
                }
                st.session_state.setdefault("classification_history", [])
                st.session_state["classification_history"].insert(0, history_item)

        except Exception as exc:
            st.error(f"Gambar tidak dapat diproses: {exc}")

    results = st.session_state.get("last_results")
    if results:
        st.divider()
        section_heading("PREDICTION", "Hasil klasifikasi", f"File: {st.session_state.get('last_filename', '-')}")
        cols = st.columns(3, gap="medium")
        for col, result in zip(cols, results):
            with col:
                render_result_card(result)

        predictions = [item["prediction"] for item in results]
        if len(set(predictions)) == 1:
            st.markdown(
                f'<div class="notice-card"><strong>Ketiga model memberikan prediksi yang sama:</strong> {predictions[0]}. '
                'Kesepakatan bukan jaminan bahwa prediksi pasti benar.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="notice-card"><strong>Hasil ketiga model berbeda.</strong> '
                'Periksa gambar dan pertimbangkan prediksi sebagai estimasi, bukan kepastian.</div>',
                unsafe_allow_html=True,
            )

        st.caption(
            "Catatan: Softmax CNN dan proporsi voting Random Forest bukan ukuran confidence yang sepenuhnya setara. "
            "LinearSVC tidak menghasilkan probabilitas secara langsung."
        )
    else:
        st.markdown(
            """
            <div class="prediction-placeholder">
                <span class="placeholder-icon">✦</span>
                <span>Hasil prediksi akan muncul di sini setelah kamu menekan tombol <strong>Analisis gambar</strong>.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =====================================================
    # RIWAYAT KLASIFIKASI
    # =====================================================
    st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
    st.divider()
    section_heading(
        "RECENT ACTIVITY",
        "Riwayat klasifikasi",
        "Daftar gambar yang pernah dianalisis selama sesi aplikasi ini."
    )

    history = st.session_state.setdefault("classification_history", [])
    if history:
        top_col, action_col = st.columns([5, 1])
        with top_col:
            st.caption(f"{len(history)} riwayat tersimpan")
        with action_col:
            if st.button("Hapus semua", key="clear_all_history", use_container_width=True):
                st.session_state["classification_history"] = []
                st.rerun()

        for item in history:
            with st.container(border=True):
                image_col, result_col, delete_col = st.columns(
                    [1.15, 4.2, 0.85],
                    vertical_alignment="center",
                    gap="large",
                )
                with image_col:
                    if item.get("thumbnail_bytes") or item.get("image_bytes"):
                        thumbnail = item.get("thumbnail_bytes") or make_history_thumbnail(item["image_bytes"])
                        thumbnail_b64 = base64.b64encode(thumbnail).decode("ascii")
                        st.markdown(
                            f'<div class="history-thumb-frame">'
                            f'<img src="data:image/jpeg;base64,{thumbnail_b64}" alt="Thumbnail riwayat" />'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="history-thumb-frame history-image-placeholder">'
                            'Gambar tidak tersedia</div>',
                            unsafe_allow_html=True,
                        )
                with result_col:
                    st.markdown(
                        '<div class="history-result-label">HASIL KLASIFIKASI</div>',
                        unsafe_allow_html=True,
                    )
                    compact_results = "  ·  ".join(
                        f"{result['model']}: **{result['prediction']}**"
                        for result in item["results"]
                    )
                    st.markdown(compact_results)
                    st.caption(item["timestamp"])
                with delete_col:
                    if st.button("Hapus", key=f"delete_history_{item['id']}", use_container_width=True):
                        st.session_state["classification_history"] = [
                            entry for entry in history if entry["id"] != item["id"]
                        ]
                        st.rerun()
    else:
        st.markdown(
            '<div class="soft-card"><span class="caption-muted">'
            'Belum ada riwayat. Hasil analisis gambar akan tersimpan di sini.</span></div>',
            unsafe_allow_html=True,
        )

elif page == "Evaluasi Model":
    section_heading("MODEL PERFORMANCE", "Evaluasi model", "Performa pada data test dari eksperimen yang telah dilakukan.")
    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if comparison_path.is_file():
        try:
            df = pd.read_csv(comparison_path)
            display_cols = [c for c in ["Model", "Accuracy", "Precision", "Recall", "F1-Score"] if c in df.columns]
            if display_cols:
                headers = "".join(f"<th>{c}</th>" for c in display_cols)
                rows = []
                for _, row in df[display_cols].iterrows():
                    cells = []
                    for col_name in display_cols:
                        value = row[col_name]
                        if col_name == "Model":
                            shown = str(value)
                        else:
                            try:
                                shown = f"{float(value):.2%}"
                            except (TypeError, ValueError):
                                shown = str(value)
                        cells.append(f"<td>{shown}</td>")
                    rows.append("<tr>" + "".join(cells) + "</tr>")
                st.markdown(
                    '<div class="evaluation-table-wrap"><table class="evaluation-table">'
                    f'<thead><tr>{headers}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
                    unsafe_allow_html=True,
                )

            metric_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-Score"] if c in df.columns]
            if "Model" in df.columns and metric_cols:
                st.markdown("**Perbandingan metrik**")
                fig, ax = plt.subplots(figsize=(10, 4.2), dpi=130)
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                x = np.arange(len(df))
                width = 0.18
                palette = ["#914454", "#C58A98", "#DDB9C1", "#6F3547"]
                for i, metric in enumerate(metric_cols):
                    values = pd.to_numeric(df[metric], errors="coerce").fillna(0).to_numpy()
                    ax.bar(x + (i - (len(metric_cols)-1)/2) * width, values, width,
                           label=metric, color=palette[i % len(palette)], zorder=3)
                ax.set_xticks(x)
                ax.set_xticklabels(df["Model"].astype(str), color="#34323A", fontsize=10)
                ax.set_ylim(0, 1.05)
                ax.set_ylabel("Skor", color="#5D5860")
                ax.tick_params(axis="y", colors="#5D5860")
                ax.grid(axis="y", color="#EEE7E9", linewidth=.8, zorder=0)
                for spine in ax.spines.values():
                    spine.set_color("#E7DDE0")
                legend = ax.legend(frameon=False, ncol=min(4, len(metric_cols)), loc="upper center",
                                   bbox_to_anchor=(.5, 1.16))
                for text_item in legend.get_texts():
                    text_item.set_color("#49434A")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            if "Training Time (seconds)" in df.columns and "Model" in df.columns:
                st.markdown("**Waktu training**")
                time_values = pd.to_numeric(df["Training Time (seconds)"], errors="coerce").fillna(0)
                fig, ax = plt.subplots(figsize=(9, 3.2), dpi=130)
                fig.patch.set_facecolor("#FFFFFF")
                ax.set_facecolor("#FFFFFF")
                bars = ax.barh(df["Model"].astype(str), time_values, color="#A45A6C", zorder=3)
                ax.set_xlabel("Detik", color="#5D5860")
                ax.tick_params(colors="#5D5860")
                ax.grid(axis="x", color="#EEE7E9", linewidth=.8, zorder=0)
                for spine in ax.spines.values():
                    spine.set_color("#E7DDE0")
                for bar, value in zip(bars, time_values):
                    ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2,
                            f"  {value:.1f}", va="center", color="#34323A", fontsize=9)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        except Exception as exc:
            st.error(f"File evaluasi tidak dapat dibaca: {exc}")
    else:
        st.markdown(
            '<div class="notice-card"><strong>Data evaluasi belum ditemukan.</strong> '
            'Pastikan file results/model_comparison.csv tersedia.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="caption-muted">Metrik ini menggambarkan hasil eksperimen pada dataset test, '
        'bukan jaminan akurasi untuk setiap gambar baru.</div>',
        unsafe_allow_html=True,
    )

elif page == "Tentang":
    section_heading("ABOUT THE PROJECT", "Mengenal Sonora", "Aplikasi klasifikasi citra untuk mengenali 30 jenis alat musik.")
    st.markdown(
        """
        <div class="soft-card">
            <h3>Tujuan proyek</h3>
            <p>
            Proyek ini membandingkan tiga algoritma machine learning dalam tugas
            klasifikasi gambar alat musik. Pengguna dapat mengunggah gambar dan
            melihat hasil prediksi dari masing-masing model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("**Ringkasan preprocessing**")
    st.markdown("""
    - CNN menerima citra RGB berukuran 224 × 224 piksel.
    - SVM dan Random Forest menggunakan fitur HOG dari citra grayscale 128 × 128 piksel.
    - Dataset terdiri dari 30 kelas alat musik.
    """)
    with st.expander("Catatan penggunaan"):
        st.write(
            "Hasil prediksi dipengaruhi kualitas gambar, sudut pengambilan, pencahayaan, "
            "dan karakteristik dataset. Gunakan gambar yang memperlihatkan objek dengan jelas."
        )
