import warnings
warnings.filterwarnings("ignore")

import hashlib
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# =========================================================
# CALIFORA | HOUSING INTELLIGENCE
# California Housing Price Prediction
# =========================================================

st.set_page_config(
    page_title="Califora | Housing Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Tampilan ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#17263f; --muted:#718096; --teal:#168b88; --paper:#f4f7fb; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f4f7fb; color:var(--ink); }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1360px; }
[data-testid="stSidebar"] { background:#101d33; border-right:1px solid #23334d; }
[data-testid="stSidebar"] > div:first-child { padding:1.35rem 1rem 1rem; }
[data-testid="stSidebar"] * { color:#e7edf6; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#aab8ca; }
.brand-wrap { display:flex; align-items:center; gap:12px; padding:8px 8px 22px; }
.brand-symbol { width:43px; height:43px; border-radius:13px; background:linear-gradient(145deg,#dcecf0,#a9d5d5); display:flex; align-items:center; justify-content:center; box-shadow:0 7px 18px rgba(0,0,0,.16); }
.brand-name { color:#fff; font-family:Manrope,sans-serif; font-size:22px; line-height:1.05; font-weight:800; letter-spacing:.3px; }
.brand-tag { color:#91a5bd; font-size:9px; letter-spacing:2.1px; font-weight:700; margin-top:5px; }
.nav-caption { color:#8094ad; font-size:10px; font-weight:800; letter-spacing:1.5px; margin:18px 0 7px 9px; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap:4px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:10px; padding:8px 11px; margin:0; color:#c4cfdd !important; font-size:13px; transition:all .15s ease; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1b2d49; color:#fff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#24466a; color:#fff !important; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stRadio"] input { accent-color:#75c5c1; }
.sidebar-foot { border-top:1px solid #293951; margin-top:22px; padding:17px 8px 5px; color:#8294aa; font-size:11px; line-height:1.8; }
.hero { background:linear-gradient(115deg,#13213d 0%,#203c5c 60%,#147f83 100%); border-radius:24px; padding:36px 40px; color:white; margin-bottom:22px; box-shadow:0 12px 28px rgba(20,42,70,.10); }
.hero h1 { font-family:Manrope,sans-serif; font-size:clamp(26px,3vw,37px); line-height:1.15; color:white; margin:8px 0 10px; font-weight:800; }
.hero p { color:#d7e4f0; max-width:760px; font-size:15px; margin:0; line-height:1.65; }
.eyebrow { color:#8ce3d8; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:700; }
.section-title { font-family:Manrope,sans-serif; font-size:22px; font-weight:800; color:#14213d; margin:18px 0 4px; }
.section-sub { color:#75839a; font-size:13px; margin-bottom:16px; }
.metric-card { background:white; border:1px solid #e8edf4; border-radius:17px; padding:18px 20px; box-shadow:0 5px 18px rgba(22,42,70,.035); min-height:112px; }
.metric-label { color:#7b8799; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.7px; }
.metric-value { font-family:Manrope,sans-serif; font-size:25px; font-weight:800; color:#172844; margin-top:6px; overflow-wrap:anywhere; }
.metric-note { color:#8995a7; font-size:11px; margin-top:2px; }
.info-card { background:white; border:1px solid #e8edf4; border-radius:17px; padding:22px 24px; box-shadow:0 5px 18px rgba(22,42,70,.025); }
.pill { display:inline-block; border-radius:99px; padding:5px 10px; background:#e4f7f4; color:#087e77; font-size:11px; font-weight:700; }
div[data-testid="stDataFrame"] { border:1px solid #e8edf4; border-radius:12px; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:700; }
div[data-testid="stTabs"] button { font-weight:600; }
div[data-testid="stMetric"] { background:white; border:1px solid #e8edf4; border-radius:14px; padding:12px 15px; }
[data-testid="stExpander"] { border-color:#e2e9f2; border-radius:12px; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

DATA_URL = "https://raw.githubusercontent.com/parmarshashank/California-Housing-Prices/master/datasets/housing/housing.csv"
FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity"
]
TARGET = "median_house_value"
NUMERIC_INPUTS = FEATURES[:-1]

# ---------- Fungsi umum ----------
def hero(kicker, title, desc):
    st.markdown(
        f"<div class='hero'><div class='eyebrow'>{kicker}</div>"
        f"<h1>{title}</h1><p>{desc}</p></div>",
        unsafe_allow_html=True
    )

def metric_card(label, value, note=""):
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div>"
        f"<div class='metric-note'>{note}</div></div>",
        unsafe_allow_html=True
    )

def money(value):
    return f"${value:,.0f}"

def data_fingerprint(df):
    hashed = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.md5(hashed).hexdigest()

def validate_dataset(df):
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        return False, missing_cols
    return True, []

def engineer_features(frame):
    d = frame.copy()
    d["rooms_per_household"] = d["total_rooms"] / d["households"].replace(0, np.nan)
    d["bedrooms_per_room"] = d["total_bedrooms"] / d["total_rooms"].replace(0, np.nan)
    d["population_per_household"] = d["population"] / d["households"].replace(0, np.nan)
    for col in ["total_rooms", "total_bedrooms", "population", "households"]:
        d[col] = np.log1p(d[col].clip(lower=0))
    return d

@st.cache_data(show_spinner="Mengambil dataset California Housing...")
def load_default_data():
    return pd.read_csv(DATA_URL)

@st.cache_data(show_spinner=False)
def train_models(data, fingerprint):
    clean = data.copy().drop_duplicates()
    X = engineer_features(clean.drop(columns=[TARGET]))
    y = pd.to_numeric(clean[TARGET], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(float)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    def make_preprocessor(scale=False):
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scaler", StandardScaler()))
        num_pipe = Pipeline(num_steps)
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        return ColumnTransformer([
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols)
        ])

    model_specs = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree": (
            DecisionTreeRegressor(max_depth=18, min_samples_leaf=5, random_state=42),
            False
        ),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=120, max_depth=22, min_samples_leaf=2,
                n_jobs=-1, random_state=42
            ),
            False
        )
    }

    models, rows, predictions = {}, [], {}
    for name, (estimator, scale) in model_specs.items():
        pipeline = Pipeline([
            ("preprocess", make_preprocessor(scale)),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        models[name] = pipeline
        predictions[name] = pred
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred)
        })

    metrics = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    return models, metrics, X_test, y_test, predictions, metrics.iloc[0]["Model"], len(clean), len(X.columns)

# ---------- Sidebar ----------
logo_svg = """<svg width='27' height='27' viewBox='0 0 64 64' fill='none' xmlns='http://www.w3.org/2000/svg'><path d='M9 29.5L32 10L55 29.5' stroke='#18344E' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'/><path d='M16 27V53H48V27' stroke='#18344E' stroke-width='5' stroke-linejoin='round'/><path d='M27 53V37H38V53' stroke='#168B88' stroke-width='5' stroke-linejoin='round'/></svg>"""
st.sidebar.markdown(
    f"<div class='brand-wrap'><div class='brand-symbol'>{logo_svg}</div>"
    "<div><div class='brand-name'>CALIFORA</div>"
    "<div class='brand-tag'>HOUSING INTELLIGENCE</div></div></div>",
    unsafe_allow_html=True
)

pages = {
    "Beranda": "Overview",
    "Dataset": "Dataset",
    "Eksplorasi Data (EDA)": "Exploratory Data Analysis",
    "Preprocessing": "Data Preprocessing",
    "Reduksi Dimensi (PCA)": "PCA Analysis",
    "Modelling & Evaluasi": "Model & Metrics",
    "Prediksi Harga": "Prediksi Harga",
    "Download Hasil": "Download Hasil",
    "Tentang Project": "Tentang Project",
}
if "active_page" not in st.session_state or st.session_state.active_page not in pages.values():
    st.session_state.active_page = "Overview"

intro_labels = ["Beranda", "Dataset", "Eksplorasi Data (EDA)"]
model_labels = ["Preprocessing", "Reduksi Dimensi (PCA)", "Modelling & Evaluasi"]
apply_labels = ["Prediksi Harga", "Download Hasil", "Tentang Project"]

def choose_intro():
    st.session_state.active_page = pages[st.session_state.nav_intro]
def choose_model():
    st.session_state.active_page = pages[st.session_state.nav_model]
def choose_apply():
    st.session_state.active_page = pages[st.session_state.nav_apply]

# Set pilihan awal tiap grup berdasarkan halaman yang sedang dibuka.
if "nav_intro" not in st.session_state:
    st.session_state.nav_intro = next((k for k in intro_labels if pages[k] == st.session_state.active_page), intro_labels[0])
if "nav_model" not in st.session_state:
    st.session_state.nav_model = next((k for k in model_labels if pages[k] == st.session_state.active_page), model_labels[0])
if "nav_apply" not in st.session_state:
    st.session_state.nav_apply = next((k for k in apply_labels if pages[k] == st.session_state.active_page), apply_labels[0])

st.sidebar.markdown("<div class='nav-caption'>PENGANTAR</div>", unsafe_allow_html=True)
st.sidebar.radio("Pengantar", intro_labels, key="nav_intro", on_change=choose_intro, label_visibility="collapsed")
st.sidebar.markdown("<div class='nav-caption'>PENGOLAHAN & MODEL</div>", unsafe_allow_html=True)
st.sidebar.radio("Pengolahan dan Model", model_labels, key="nav_model", on_change=choose_model, label_visibility="collapsed")
st.sidebar.markdown("<div class='nav-caption'>PENERAPAN</div>", unsafe_allow_html=True)
st.sidebar.radio("Penerapan", apply_labels, key="nav_apply", on_change=choose_apply, label_visibility="collapsed")
page = st.session_state.active_page

st.sidebar.markdown(
    "<div class='sidebar-foot'><b>CALIFORNIA HOUSING PROJECT</b><br>Machine Learning · 2026<br>Disusun oleh: Hasria</div>",
    unsafe_allow_html=True
)

# ---------- Memuat dan memilih dataset ----------
if "housing_data" not in st.session_state:
    st.session_state.housing_data = None
if "data_source_name" not in st.session_state:
    st.session_state.data_source_name = "Dataset publik California Housing"

with st.sidebar.expander("Dataset yang digunakan", expanded=False):
    uploaded_file = st.file_uploader("Upload dataset CSV", type=["csv"], key="housing_upload")
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            valid, missing_columns = validate_dataset(uploaded_df)
            if valid:
                st.session_state.housing_data = uploaded_df
                st.session_state.data_source_name = uploaded_file.name
                st.success("Dataset berhasil dipilih.")
            else:
                st.error("Kolom wajib belum lengkap: " + ", ".join(missing_columns))
        except Exception as exc:
            st.error(f"File CSV tidak dapat dibaca: {exc}")
    if st.button("Gunakan dataset bawaan", use_container_width=True):
        st.session_state.housing_data = None
        st.session_state.data_source_name = "Dataset publik California Housing"
        st.rerun()

try:
    if st.session_state.housing_data is not None:
        raw = st.session_state.housing_data.copy()
    else:
        raw = load_default_data()
    valid, missing_columns = validate_dataset(raw)
    if not valid:
        st.error("Dataset tidak memiliki kolom wajib: " + ", ".join(missing_columns))
        st.stop()
except Exception as exc:
    st.error("Dataset belum berhasil dimuat. Periksa koneksi internet atau unggah file CSV California Housing.")
    st.code(str(exc))
    st.stop()

# Pastikan kolom numerik dapat dibaca sebagai angka
for col in NUMERIC_INPUTS + [TARGET]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

# Data target kosong tidak bisa digunakan untuk training
model_data = raw.dropna(subset=[TARGET]).copy()
fingerprint = data_fingerprint(model_data)

with st.spinner("Menyiapkan model dan menghitung evaluasi..."):
    models, metrics, X_test, y_test, predictions, best_name, n_rows, n_features = train_models(
        model_data, fingerprint
    )

# ---------- OVERVIEW ----------
if page == "Overview":
    hero(
        "DATA SCIENCE · REGRESSION",
        "Understand the market. Estimate the value.",
        "Eksplorasi data perumahan California dan prediksi median harga rumah menggunakan Machine Learning. "
        "Satu dashboard untuk memahami data, membandingkan model, dan mencoba prediksi."
    )
    a, b, c, d = st.columns(4)
    with a:
        metric_card("Total observasi", f"{len(raw):,}", "baris dataset terpilih")
    with b:
        metric_card("Jumlah fitur", "9", "variabel input")
    with c:
        metric_card("Model terbaik", best_name, "berdasarkan R² data testing")
    with d:
        metric_card("R² model terbaik", f"{metrics.iloc[0]['R²']:.3f}", "semakin mendekati 1 semakin baik")

    st.markdown("<div class='section-title'>Project at a glance</div>"
                "<div class='section-sub'>Ringkasan proses analisis yang dilakukan dalam aplikasi.</div>",
                unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("""
        <div class='info-card'>
        <span class='pill'>REGRESSION PROJECT</span>
        <h3 style='margin:12px 0 6px;color:#172844'>California Housing Price Prediction</h3>
        <p style='color:#718096;font-size:14px'>Project ini mempelajari hubungan karakteristik wilayah dan rumah terhadap median harga rumah. Target prediksi berupa nilai kontinu (USD), sehingga termasuk supervised learning jenis regresi.</p>
        <ul style='color:#53647c;font-size:13px;line-height:1.9'>
        <li>EDA: statistik, missing values, distribusi, korelasi, dan lokasi.</li>
        <li>Preprocessing: imputasi, encoding, dan feature engineering.</li>
        <li>Model: Linear Regression, Decision Tree, dan Random Forest.</li>
        <li>Evaluasi: MAE, RMSE, dan R² pada data testing.</li>
        </ul></div>
        """, unsafe_allow_html=True)
    with right:
        sample = raw.sample(min(900, len(raw)), random_state=42)
        fig = px.scatter(
            sample, x="longitude", y="latitude", color=TARGET,
            color_continuous_scale="Tealgrn", opacity=.65,
            labels={TARGET: "Median value (USD)"},
            title="Sebaran lokasi & harga rumah"
        )
        fig.update_layout(height=340, margin=dict(l=5, r=5, t=45, b=5))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("<div class='section-title'>Alur pengerjaan</div>", unsafe_allow_html=True)
    steps = st.columns(5)
    for col, num, title, sub in zip(
        steps, ["01", "02", "03", "04", "05"],
        ["Load data", "EDA", "Preprocessing", "Modeling", "Evaluation"],
        ["Mengenali dataset", "Memahami pola", "Menyiapkan fitur", "Melatih algoritma", "Mengukur hasil"]
    ):
        with col:
            st.markdown(
                f"<div class='metric-card'><div class='metric-label'>{num}</div>"
                f"<b style='color:#172844'>{title}</b><div class='metric-note'>{sub}</div></div>",
                unsafe_allow_html=True
            )
    st.caption(f"Sumber data aktif: {st.session_state.data_source_name}")

# ---------- DATASET ----------
elif page == "Dataset":
    hero("DATA INPUT", "Dataset overview", "Lihat dataset yang digunakan, unggah data CSV yang sesuai, dan periksa struktur datanya.")
    a, b, c, d = st.columns(4)
    with a: metric_card("Jumlah baris", f"{raw.shape[0]:,}", "observasi")
    with b: metric_card("Jumlah kolom", str(raw.shape[1]), "termasuk target")
    with c: metric_card("Missing values", f"{int(raw.isna().sum().sum()):,}", "seluruh kolom")
    with d: metric_card("Data duplikat", f"{int(raw.duplicated().sum()):,}", "baris terduplikasi")
    st.markdown("**Preview dataset**")
    st.dataframe(raw.head(25), use_container_width=True, hide_index=True)
    st.markdown("**Informasi kolom**")
    info = pd.DataFrame({
        "Kolom": raw.columns,
        "Tipe data": raw.dtypes.astype(str).values,
        "Jumlah nilai terisi": raw.notna().sum().values,
        "Jumlah nilai kosong": raw.isna().sum().values,
        "Nilai unik": raw.nunique(dropna=True).values
    })
    st.dataframe(info, use_container_width=True, hide_index=True)
    st.markdown("**Sumber dataset**")
    st.write(st.session_state.data_source_name)
    st.caption("Dataset upload harus memiliki sembilan fitur input California Housing dan target median_house_value.")

# ---------- DATA PREPROCESSING ----------
elif page == "Data Preprocessing":
    hero("DATA PREPARATION", "Data preprocessing", "Pemeriksaan kualitas data dan tahapan persiapan sebelum model dilatih.")
    missing = raw.isna().sum().sort_values(ascending=False)
    dup_count = int(raw.duplicated().sum())
    a, b, c = st.columns(3)
    with a: metric_card("Missing values", f"{int(missing.sum()):,}", "sebelum imputasi")
    with b: metric_card("Duplikat", f"{dup_count:,}", "baris identik")
    with c: metric_card("Target kosong", f"{int(raw[TARGET].isna().sum()):,}", "tidak dipakai saat training")
    st.markdown("**1. Pemeriksaan nilai kosong**")
    miss_table = missing.rename("Jumlah kosong").reset_index().rename(columns={"index": "Kolom"})
    st.dataframe(miss_table, use_container_width=True, hide_index=True)
    st.markdown("**2. Pemeriksaan duplikasi**")
    st.write(f"Ditemukan {dup_count:,} baris duplikat. Duplikat dikeluarkan dari proses pelatihan model.")
    st.markdown("**3. Strategi penanganan data pada pipeline model**")
    st.markdown("""
    - Fitur numerik: nilai kosong diisi menggunakan median.
    - Fitur kategori `ocean_proximity`: nilai kosong diisi menggunakan modus.
    - Fitur kategori: diubah menjadi representasi numerik dengan One-Hot Encoding.
    - Linear Regression: fitur numerik distandardisasi.
    - Fitur turunan: rasio kamar per rumah tangga, rasio kamar tidur per kamar, dan populasi per rumah tangga.
    - Data dibagi menjadi 80% training dan 20% testing.
    """)
    st.info("Imputer, encoder, dan scaler berada di dalam Pipeline. Parameter preprocessing dipelajari dari data training agar mengurangi risiko data leakage.")
    st.markdown("**4. Ringkasan data setelah pemeriksaan dasar**")
    cleaned_preview = raw.drop_duplicates().copy()
    st.write(f"Jumlah baris setelah menghapus duplikat: **{len(cleaned_preview):,}**")
    st.write(f"Jumlah baris dengan target tersedia untuk pemodelan: **{len(model_data):,}**")

# ---------- EDA ----------
elif page == "Exploratory Data Analysis":
    hero("STEP 01 · UNDERSTAND THE DATA", "Exploratory Data Analysis", "Kenali struktur, kualitas, distribusi, dan hubungan antarvariabel sebelum membangun model.")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "Distribusi", "Korelasi", "Kategori & Lokasi", "Pemeriksaan EDA"]
    )
    with tab1:
        a, b, c = st.columns(3)
        with a: metric_card("Rows", f"{len(raw):,}", "total data")
        with b: metric_card("Columns", str(raw.shape[1]), "termasuk target")
        with c: metric_card("Missing cells", f"{int(raw.isna().sum().sum()):,}", "perlu diperiksa")
        st.markdown("**Statistik deskriptif**")
        st.dataframe(raw.describe(include="all").T, use_container_width=True)
    with tab2:
        numeric_cols = raw.select_dtypes(include=np.number).columns.tolist()
        selected_col = st.selectbox(
            "Pilih variabel numerik", numeric_cols,
            index=numeric_cols.index(TARGET) if TARGET in numeric_cols else 0
        )
        left, right = st.columns(2)
        with left:
            fig = px.histogram(raw, x=selected_col, nbins=45, marginal="box",
                               title=f"Distribusi {selected_col}",
                               color_discrete_sequence=["#13a89e"])
            fig.update_layout(height=390)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.box(raw, y=selected_col, title=f"Boxplot {selected_col}",
                         color_discrete_sequence=["#ff8066"])
            fig.update_layout(height=390)
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Histogram memperlihatkan bentuk distribusi, sedangkan boxplot membantu melihat rentang dan potensi pencilan.")
    with tab3:
        corr = raw.select_dtypes(include=np.number).corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, aspect="auto", title="Correlation heatmap")
        fig.update_layout(height=620)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Korelasi menunjukkan hubungan linear antarvariabel, bukan bukti sebab-akibat.")
    with tab4:
        left, right = st.columns(2)
        with left:
            counts = raw["ocean_proximity"].value_counts(dropna=False).reset_index()
            counts.columns = ["Kategori", "Jumlah"]
            fig = px.bar(counts, x="Kategori", y="Jumlah", color="Kategori",
                         title="Jumlah data berdasarkan ocean proximity")
            fig.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            sample = raw.sample(min(2500, len(raw)), random_state=42)
            fig = px.scatter(
                sample, x="longitude", y="latitude", color=TARGET,
                size="population", size_max=10, opacity=.65,
                color_continuous_scale="Tealgrn",
                hover_data=["median_income", "housing_median_age", "ocean_proximity"],
                title="Sebaran lokasi berdasarkan median harga"
            )
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
    with tab5:
        numeric = raw.select_dtypes(include=np.number)
        skew_table = numeric.skew(numeric_only=True).sort_values(ascending=False).rename("Skewness").reset_index()
        skew_table.columns = ["Variabel", "Skewness"]
        unique_table = pd.DataFrame({
            "Variabel": raw.columns,
            "Jumlah nilai unik": raw.nunique(dropna=True).values,
            "Rasio nilai unik": (raw.nunique(dropna=True) / max(len(raw), 1)).round(4).values
        })
        st.markdown("**Ringkasan pemeriksaan kualitas dan karakteristik data**")
        checks = pd.DataFrame([
            ["Nilai kosong", int(raw.isna().sum().sum()), "Perlu strategi imputasi atau pemeriksaan"],
            ["Baris duplikat", int(raw.duplicated().sum()), "Diperiksa sebelum pemodelan"],
            ["Target kosong", int(raw[TARGET].isna().sum()), "Baris target kosong tidak dapat dilatih"],
            ["Nilai target maksimum", float(raw[TARGET].max()), "Periksa nilai ekstrem atau batas atas dataset"]
        ], columns=["Pemeriksaan", "Hasil", "Catatan"])
        st.dataframe(checks, use_container_width=True, hide_index=True)
        st.markdown("**Skewness fitur numerik**")
        st.dataframe(skew_table.round(3), use_container_width=True, hide_index=True)
        st.markdown("**Rasio nilai unik**")
        st.dataframe(unique_table, use_container_width=True, hide_index=True)
        st.caption("Nilai ekstrem tidak otomatis dihapus. Perlu ditinjau berdasarkan konteks dataset.")

# ---------- PCA ----------
elif page == "PCA Analysis":
    hero("DIMENSION REDUCTION", "Principal Component Analysis", "Eksplorasi reduksi dimensi pada fitur numerik untuk melihat seberapa banyak variasi data yang dapat diringkas.")
    st.warning("PCA pada halaman ini merupakan analisis eksploratif. Target median_house_value tidak dimasukkan ke dalam fitur PCA. Hasil ini tidak menggantikan pipeline evaluasi model.")
    pca_source = engineer_features(raw.drop(columns=[TARGET]))
    pca_numeric = pca_source.select_dtypes(include=np.number)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputer.fit_transform(pca_numeric))
    max_components = min(scaled.shape[1], scaled.shape[0])
    pca = PCA(n_components=max_components, random_state=42)
    pca.fit(scaled)
    variance = pca.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    pca_table = pd.DataFrame({
        "Komponen": [f"PC{i+1}" for i in range(len(variance))],
        "Varians dijelaskan": variance,
        "Varians kumulatif": cumulative
    })
    count_95 = int(np.argmax(cumulative >= 0.95) + 1) if np.any(cumulative >= 0.95) else len(cumulative)
    a, b, c = st.columns(3)
    with a: metric_card("Fitur numerik", str(pca_numeric.shape[1]), "setelah feature engineering")
    with b: metric_card("Komponen untuk ≥95%", str(count_95), "berdasarkan varians kumulatif")
    with c: metric_card("Varians kumulatif", f"{cumulative[count_95-1]*100:.2f}%", "pada komponen terpilih")
    fig = px.line(pca_table, x="Komponen", y="Varians kumulatif", markers=True,
                  title="Cumulative explained variance")
    fig.add_hline(y=0.95, line_dash="dash", annotation_text="95%")
    fig.update_layout(yaxis_tickformat=".0%", height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Tabel explained variance**")
    st.dataframe(pca_table.style.format({
        "Varians dijelaskan": "{:.2%}", "Varians kumulatif": "{:.2%}"
    }), use_container_width=True, hide_index=True)
    st.caption("Nilai PCA dihitung ulang dari dataset aktif. Untuk pemodelan prediksi, imputasi, scaling, dan PCA harus di-fit pada data training saja.")

# ---------- MODEL ----------
elif page == "Model & Metrics":
    hero("STEP 02 · TRAIN & EVALUATE", "Model performance", "Membandingkan tiga algoritma regresi dengan pembagian data training dan testing yang konsisten.")
    st.markdown("<div class='section-title'>Evaluation metrics</div>"
                "<div class='section-sub'>Pengujian dilakukan pada data testing (20% dari dataset).</div>",
                unsafe_allow_html=True)
    best = metrics.iloc[0]
    cols = st.columns(3)
    with cols[0]: metric_card("Best model", best["Model"], "peringkat R² tertinggi")
    with cols[1]: metric_card("RMSE", money(best["RMSE"]), "lebih kecil lebih baik")
    with cols[2]: metric_card("MAE", money(best["MAE"]), "rata-rata selisih absolut")
    st.markdown("**Perbandingan metrik setiap model**")
    st.dataframe(metrics.style.format({
        "MAE": "${:,.2f}", "RMSE": "${:,.2f}", "R²": "{:.4f}"
    }), use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        fig = px.bar(metrics, x="Model", y="R²", color="Model", text_auto=".3f",
                     title="R² score comparison")
        fig.update_layout(showlegend=False, height=370)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        long_metrics = metrics.melt(
            id_vars="Model", value_vars=["MAE", "RMSE"],
            var_name="Metric", value_name="USD"
        )
        fig = px.bar(long_metrics, x="Model", y="USD", color="Metric",
                     barmode="group", title="Error comparison (USD)")
        fig.update_layout(height=370)
        st.plotly_chart(fig, use_container_width=True)
    chosen = st.selectbox("Lihat detail prediksi model", metrics["Model"].tolist(),
                          index=metrics["Model"].tolist().index(best_name))
    pred = predictions[chosen]
    detail = pd.DataFrame({
        "Aktual (USD)": y_test.values[:250],
        "Prediksi (USD)": pred[:250]
    })
    detail["Error absolut"] = (detail["Aktual (USD)"] - detail["Prediksi (USD)"]).abs()
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=y_test.values[:250], mode="lines", name="Aktual"))
    fig.add_trace(go.Scatter(y=pred[:250], mode="lines", name="Prediksi"))
    fig.update_layout(
        title=f"Aktual vs prediksi — {chosen} (maksimal 250 sampel)",
        xaxis_title="Sampel testing", yaxis_title="Median house value (USD)", height=380
    )
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Lihat tabel contoh hasil prediksi"):
        st.dataframe(detail.round(2), use_container_width=True, hide_index=True)
    st.caption("MAE dan RMSE dinyatakan dalam USD. R² mengukur proporsi variasi target yang dapat dijelaskan model. Hasil dihitung saat aplikasi dijalankan.")

# ---------- PREDIKSI ----------
elif page == "Prediksi Harga":
    hero("STEP 03 · INTERACTIVE PREDICTION", "Estimate a home value", "Masukkan karakteristik wilayah dan rumah untuk memperoleh estimasi median harga rumah.")
    st.markdown(f"<span class='pill'>MODEL AKTIF · {best_name.upper()}</span>", unsafe_allow_html=True)
    med = raw[NUMERIC_INPUTS].median(numeric_only=True)
    ocean_options = sorted(raw["ocean_proximity"].dropna().astype(str).unique().tolist())
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            longitude = st.slider("Longitude", -124.35, -114.31,
                                  float(np.clip(med["longitude"], -124.35, -114.31)), 0.01)
            latitude = st.slider("Latitude", 32.54, 41.95,
                                 float(np.clip(med["latitude"], 32.54, 41.95)), 0.01)
            age = st.slider("Housing median age (tahun)", 1, 52,
                            int(np.clip(med["housing_median_age"], 1, 52)))
        with c2:
            rooms = st.number_input("Total rooms", min_value=1, value=max(1, int(med["total_rooms"])), step=10)
            bedrooms = st.number_input("Total bedrooms", min_value=1, value=max(1, int(med["total_bedrooms"])), step=5)
            population = st.number_input("Population", min_value=1, value=max(1, int(med["population"])), step=10)
        with c3:
            households = st.number_input("Households", min_value=1, value=max(1, int(med["households"])), step=5)
            income = st.slider("Median income", 0.5, 15.0,
                               float(np.clip(med["median_income"], 0.5, 15.0)), 0.1)
            ocean = st.selectbox("Ocean proximity", ocean_options)
        submitted = st.form_submit_button("Calculate estimated value", type="primary", use_container_width=True)
    if submitted:
        new_data = pd.DataFrame([{
            "longitude": longitude, "latitude": latitude,
            "housing_median_age": age, "total_rooms": rooms,
            "total_bedrooms": bedrooms, "population": population,
            "households": households, "median_income": income,
            "ocean_proximity": ocean
        }])
        estimate = float(models[best_name].predict(engineer_features(new_data))[0])
        st.markdown("<div class='info-card' style='margin-top:18px'>", unsafe_allow_html=True)
        st.markdown("<div class='metric-label'>ESTIMATED MEDIAN HOUSE VALUE</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='font-family:Manrope;font-size:42px;font-weight:800;color:#087e77;margin:6px 0'>{money(estimate)}</div>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<div style='color:#718096;font-size:13px'>Prediksi menggunakan {best_name}. "
            "Hasil merupakan estimasi model, bukan penilaian resmi properti.</div>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)
        result_row = new_data.copy()
        result_row["estimated_median_house_value_usd"] = estimate
        st.download_button(
            "Download hasil prediksi (CSV)",
            data=result_row.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_california_housing.csv",
            mime="text/csv"
        )

# ---------- DOWNLOAD ----------
elif page == "Download Hasil":
    hero("EXPORT DATA", "Download analysis results", "Unduh tabel evaluasi model dan dataset yang sedang digunakan.")
    st.markdown("**1. Download perbandingan model**")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.download_button(
        "Download metrik model (CSV)",
        data=metrics.to_csv(index=False).encode("utf-8"),
        file_name="hasil_evaluasi_model.csv",
        mime="text/csv"
    )
    st.markdown("**2. Download dataset aktif**")
    st.write(f"Dataset: {st.session_state.data_source_name} · {len(raw):,} baris")
    st.download_button(
        "Download dataset (CSV)",
        data=raw.to_csv(index=False).encode("utf-8"),
        file_name="california_housing_dataset.csv",
        mime="text/csv"
    )
    st.markdown("**3. Download contoh hasil prediksi data testing**")
    export_predictions = pd.DataFrame({
        "Aktual_USD": y_test.values,
        "Prediksi_USD": predictions[best_name]
    })
    export_predictions["Error_Absolut_USD"] = (
        export_predictions["Aktual_USD"] - export_predictions["Prediksi_USD"]
    ).abs()
    st.download_button(
        "Download hasil prediksi testing (CSV)",
        data=export_predictions.to_csv(index=False).encode("utf-8"),
        file_name="prediksi_data_testing.csv",
        mime="text/csv"
    )

# ---------- TENTANG ----------
else:
    hero("PROJECT PROFILE", "About this project", "Aplikasi pembelajaran Machine Learning berbasis web menggunakan Python dan Streamlit.")
    st.markdown("""
    <div class='info-card'>
    <h3 style='color:#172844'>Tujuan</h3>
    <p style='color:#718096'>Menerapkan tahapan analisis data hingga pemodelan regresi dalam aplikasi web interaktif. Aplikasi menyediakan eksplorasi dataset, preprocessing, PCA eksploratif, pelatihan model, evaluasi, dan prediksi harga rumah.</p>
    <h3 style='color:#172844'>Dataset</h3>
    <p style='color:#718096'>California Housing Prices. Dataset memuat karakteristik wilayah dan perumahan di California. Target prediksi adalah <b>median_house_value</b> dalam USD.</p>
    <h3 style='color:#172844'>Algoritma</h3>
    <ul style='color:#718096;line-height:1.9'>
    <li><b>Linear Regression</b> — model regresi sebagai baseline.</li>
    <li><b>Decision Tree Regressor</b> — model berbasis aturan percabangan.</li>
    <li><b>Random Forest Regressor</b> — gabungan beberapa decision tree.</li>
    </ul>
    <h3 style='color:#172844'>Evaluasi</h3>
    <p style='color:#718096'>MAE dan RMSE mengukur besar kesalahan prediksi, sedangkan R² menunjukkan kemampuan model menjelaskan variasi target.</p>
    <h3 style='color:#172844'>Penyusun</h3>
    <p style='color:#718096'><b>Nama:</b> Hasria<br><b>Mata kuliah:</b> Machine Learning<br><b>Platform:</b> Python, Pandas, NumPy, Plotly, Scikit-learn, Streamlit.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Struktur project</div>", unsafe_allow_html=True)
    st.code(
        "UAS_MACHINELEARNING_HASRIA/\n"
        "├── app.py\n"
        "├── requirements.txt\n"
        "├── README.md\n"
        "├── DEPLOYMENT_GUIDE.md\n"
        "├── notebooks/\n"
        "└── .streamlit/\n"
        "    └── config.toml",
        language="text"
    )

st.markdown(
    "<hr style='border:0;border-top:1px solid #e5ebf2;margin-top:34px'>"
    "<div style='text-align:center;color:#94a0b1;font-size:11px'>"
    "CALIFORA · HOUSING INTELLIGENCE | MACHINE LEARNING PROJECT BY HASRIA</div>",
    unsafe_allow_html=True
)
