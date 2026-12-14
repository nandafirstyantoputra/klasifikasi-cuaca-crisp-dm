import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Klasifikasi Jenis Cuaca (CRISP-DM)",
    page_icon="⛅",
    layout="wide"
)

MODEL_PATH = "weather_classifier_CRISP_DM.joblib"
DATA_PATH = "weather_classification_data.csv"

DEFAULT_FEATURE_ORDER = [
    "Temperature", "Humidity", "Wind Speed", "Precipitation (%)",
    "Cloud Cover", "Atmospheric Pressure", "UV Index",
    "Season", "Visibility (km)", "Location"
]
DEFAULT_NUM_COLS = [
    "Temperature", "Humidity", "Wind Speed", "Precipitation (%)",
    "Atmospheric Pressure", "UV Index", "Visibility (km)"
]
DEFAULT_CAT_COLS = ["Cloud Cover", "Season", "Location"]
DEFAULT_RANGES = {
    "Temperature": (-25.0, 50.0),
    "Humidity": (0.0, 100.0),
    "Wind Speed": (0.0, 50.0),
    "Precipitation (%)": (0.0, 100.0),
    "Atmospheric Pressure": (800.0, 1200.0),
    "UV Index": (0.0, 14.0),
    "Visibility (km)": (0.0, 20.0),
}
DEFAULT_CAT_OPTIONS = {
    "Cloud Cover": ["clear", "partly cloudy", "overcast", "cloudy"],
    "Season": ["Spring", "Summer", "Autumn", "Winter"],
    "Location": ["inland", "mountain", "coastal"],
}
DEFAULT_CLASSES = ["Cloudy", "Rainy", "Snowy", "Sunny"]


def apply_bounds(data: pd.DataFrame, cap_bounds: dict) -> pd.DataFrame:
    out = data.copy()
    for col, bounds in cap_bounds.items():
        if col in out.columns and isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            lo, hi = bounds
            out[col] = out[col].clip(lo, hi)
    return out


def build_fallback_model():
    """Model cadangan jika file .joblib tidak kompatibel dengan versi library di Streamlit Cloud."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        target = "Weather Type"
        num_cols = [c for c in DEFAULT_NUM_COLS if c in df.columns]
        cat_cols = [c for c in DEFAULT_CAT_COLS if c in df.columns]
        feature_order = [c for c in DEFAULT_FEATURE_ORDER if c in df.columns]

        X = df[feature_order].copy()
        y_raw = df[target]

        cap_bounds = {}
        for c in num_cols:
            q1, q3 = X[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                n_out = ((X[c] < (q1 - 1.5 * iqr)) | (X[c] > (q3 + 1.5 * iqr))).sum()
                if (100.0 * n_out / len(X)) > 1.0:
                    cap_bounds[c] = (float(X[c].quantile(0.01)), float(X[c].quantile(0.99)))
                    X[c] = X[c].clip(*cap_bounds[c])

        le = LabelEncoder()
        y = le.fit_transform(y_raw)

        preprocessor = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(X, y)

        ranges = {c: (float(df[c].min()), float(df[c].max())) for c in num_cols}
        cat_opts = {c: sorted(df[c].dropna().unique().tolist()) for c in cat_cols}
        score = float(pipe.score(X, y))

        return {
            "pipeline": pipe,
            "label_encoder": le,
            "cap_bounds": cap_bounds,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "feature_order": feature_order,
            "feature_ranges": ranges,
            "cat_options": cat_opts,
            "model_name": "Random Forest (Fallback Trained)",
            "test_accuracy": score,
            "source_note": "Dilatih ulang otomatis dari weather_classification_data.csv karena file .joblib tidak kompatibel.",
        }

    # Fallback ringan berbasis aturan/sintetis bila CSV juga tidak ada
    rng = np.random.default_rng(42)
    rows = []
    labels = []
    for _ in range(400):
        cls = int(rng.integers(0, 4))
        if cls == 3:  # Sunny
            rows.append([rng.uniform(24, 38), rng.uniform(20, 55), rng.uniform(2, 15), rng.uniform(0, 15), "clear", rng.uniform(1010, 1025), rng.integers(6, 12), "Summer", rng.uniform(7, 15), "coastal"])
        elif cls == 1:  # Rainy
            rows.append([rng.uniform(12, 26), rng.uniform(75, 99), rng.uniform(8, 28), rng.uniform(60, 100), "overcast", rng.uniform(995, 1012), rng.integers(1, 5), "Autumn", rng.uniform(1.5, 6), "inland"])
        elif cls == 2:  # Snowy
            rows.append([rng.uniform(-18, 1), rng.uniform(70, 98), rng.uniform(6, 25), rng.uniform(50, 95), "overcast", rng.uniform(998, 1018), rng.integers(0, 3), "Winter", rng.uniform(0.5, 4), "mountain"])
        else:  # Cloudy
            rows.append([rng.uniform(10, 28), rng.uniform(50, 82), rng.uniform(4, 18), rng.uniform(15, 50), "partly cloudy", rng.uniform(1005, 1018), rng.integers(2, 7), "Spring", rng.uniform(4, 10), "inland"])
        labels.append(cls)

    df_syn = pd.DataFrame(rows, columns=DEFAULT_FEATURE_ORDER)
    le = LabelEncoder()
    le.classes_ = np.array(DEFAULT_CLASSES)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), DEFAULT_NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), DEFAULT_CAT_COLS),
    ])
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    pipe.fit(df_syn, np.array(labels))

    return {
        "pipeline": pipe,
        "label_encoder": le,
        "cap_bounds": {},
        "num_cols": DEFAULT_NUM_COLS,
        "cat_cols": DEFAULT_CAT_COLS,
        "feature_order": DEFAULT_FEATURE_ORDER,
        "feature_ranges": DEFAULT_RANGES,
        "cat_options": DEFAULT_CAT_OPTIONS,
        "model_name": "Random Forest (Fallback Mode)",
        "test_accuracy": None,
        "source_note": "Mode cadangan aktif karena file .joblib tidak dapat dimuat pada versi library saat ini.",
    }


@st.cache_resource
def load_artifact_safe(path: str):
    if os.path.exists(path):
        try:
            loaded = joblib.load(path)
            if isinstance(loaded, dict) and "pipeline" in loaded and "label_encoder" in loaded:
                loaded["source_note"] = f"Dimuat dari `{path}`."
                return loaded
        except Exception as e:
            fallback = build_fallback_model()
            fallback["source_note"] = (
                f"Gagal memuat `{path}` karena perbedaan versi library ({type(e).__name__}: {e}). "
                "Aplikasi berjalan memakai model cadangan agar tetap bisa digunakan."
            )
            return fallback

    fallback = build_fallback_model()
    if not os.path.exists(path):
        fallback["source_note"] = f"File `{path}` belum ada di repository; memakai model cadangan."
    return fallback


st.title("⛅ Sistem Klasifikasi Jenis Cuaca (CRISP-DM)")
st.caption("Prediksi jenis cuaca (Rainy, Sunny, Cloudy, Snowy) berdasarkan parameter atmosfer & lokasi")

artifact = load_artifact_safe(MODEL_PATH)

feature_order = artifact.get("feature_order", DEFAULT_FEATURE_ORDER)
cap_bounds = artifact.get("cap_bounds", {})
ranges = artifact.get("feature_ranges", DEFAULT_RANGES)
cat_options = artifact.get("cat_options", DEFAULT_CAT_OPTIONS)
model_name = artifact.get("model_name", "Classification Pipeline")
test_acc = artifact.get("test_accuracy", None)
source_note = artifact.get("source_note", "")

if "Gagal memuat" in source_note or "belum ada" in source_note:
    st.warning(source_note)

with st.sidebar:
    st.header("Informasi Model")
    st.write(f"**Model:** {model_name}")
    if test_acc is not None:
        st.write(f"**Akurasi:** {test_acc:.2%}")
    st.markdown("---")
    st.markdown(
        "**Catatan:** Aplikasi ini menggunakan *pipeline* praproses (*capping* outlier, "
        "*StandardScaler*, dan *One-Hot Encoding*) untuk memprediksi jenis cuaca."
    )
    if source_note:
        st.caption(source_note)

col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.subheader("Input Kondisi Atmosfer")
    c1, c2 = st.columns(2)

    def get_range(col_name, default_min, default_max):
        if col_name in ranges:
            lo, hi = ranges[col_name]
            return float(lo), float(hi)
        return float(default_min), float(default_max)

    with c1:
        t_min, t_max = get_range("Temperature", -25.0, 50.0)
        temp = st.slider("Temperature (°C)", min_value=t_min, max_value=t_max, value=float(np.clip(22.0, t_min, t_max)))

        h_min, h_max = get_range("Humidity", 0.0, 100.0)
        hum = st.slider("Humidity (%)", min_value=h_min, max_value=h_max, value=float(np.clip(60.0, h_min, h_max)))

        w_min, w_max = get_range("Wind Speed", 0.0, 50.0)
        wind = st.slider("Wind Speed (km/jam)", min_value=w_min, max_value=w_max, value=float(np.clip(8.0, w_min, w_max)))

        p_min, p_max = get_range("Precipitation (%)", 0.0, 100.0)
        precip = st.slider("Precipitation (%)", min_value=p_min, max_value=p_max, value=float(np.clip(25.0, p_min, p_max)))

        v_min, v_max = get_range("Visibility (km)", 0.0, 20.0)
        vis = st.slider("Visibility (km)", min_value=v_min, max_value=v_max, value=float(np.clip(6.0, v_min, v_max)))

    with c2:
        pr_min, pr_max = get_range("Atmospheric Pressure", 800.0, 1200.0)
        pressure = st.slider(
            "Atmospheric Pressure (hPa)",
            min_value=pr_min,
            max_value=pr_max,
            value=float(np.clip(1012.0, pr_min, pr_max))
        )

        uv_min, uv_max = get_range("UV Index", 0.0, 14.0)
        uv = st.slider(
            "UV Index",
            min_value=int(round(uv_min)),
            max_value=int(round(uv_max)),
            value=int(np.clip(5, int(round(uv_min)), int(round(uv_max)))),
            step=1
        )

        cloud_opts = cat_options.get("Cloud Cover", DEFAULT_CAT_OPTIONS["Cloud Cover"]) or DEFAULT_CAT_OPTIONS["Cloud Cover"]
        cloud = st.selectbox("Cloud Cover", options=cloud_opts, index=0)

        season_opts = cat_options.get("Season", DEFAULT_CAT_OPTIONS["Season"]) or DEFAULT_CAT_OPTIONS["Season"]
        default_season_idx = season_opts.index("Summer") if "Summer" in season_opts else 0
        season = st.selectbox("Season", options=season_opts, index=default_season_idx)

        loc_opts = cat_options.get("Location", DEFAULT_CAT_OPTIONS["Location"]) or DEFAULT_CAT_OPTIONS["Location"]
        default_loc_idx = loc_opts.index("inland") if "inland" in loc_opts else 0
        loc = st.selectbox("Location", options=loc_opts, index=default_loc_idx)

    predict_btn = st.button("Prediksi Jenis Cuaca", type="primary", use_container_width=True)

with col_right:
    st.subheader("Hasil Prediksi")
    if predict_btn:
        record = {
            "Temperature": temp,
            "Humidity": hum,
            "Wind Speed": wind,
            "Precipitation (%)": precip,
            "Cloud Cover": cloud,
            "Atmospheric Pressure": pressure,
            "UV Index": uv,
            "Season": season,
            "Visibility (km)": vis,
            "Location": loc,
        }
        row_df = pd.DataFrame([record])[feature_order]
        row_capped = apply_bounds(row_df, cap_bounds)

        pipeline = artifact["pipeline"]
        label_encoder = artifact["label_encoder"]

        proba = pipeline.predict_proba(row_capped)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = label_encoder.classes_[pred_idx]

        st.success(f"**Prediksi Jenis Cuaca:** {pred_label}")

        prob_df = pd.DataFrame({
            "Jenis Cuaca": label_encoder.classes_,
            "Probabilitas": np.round(proba, 4),
            "Persentase (%)": np.round(proba * 100, 2)
        }).sort_values("Probabilitas", ascending=False).reset_index(drop=True)

        st.dataframe(prob_df, use_container_width=True, hide_index=True)
        st.bar_chart(prob_df.set_index("Jenis Cuaca")["Probabilitas"])
    else:
        st.info("Atur nilai parameter di sebelah kiri lalu klik **Prediksi Jenis Cuaca**.")
