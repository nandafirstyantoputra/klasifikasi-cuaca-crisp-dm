import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Jenis Cuaca (CRISP-DM)",
    page_icon="⛅",
    layout="wide"
)

MODEL_PATH = "weather_classifier_CRISP_DM.joblib"


def apply_bounds(data: pd.DataFrame, cap_bounds: dict) -> pd.DataFrame:
    out = data.copy()
    for col, (lo, hi) in cap_bounds.items():
        if col in out.columns:
            out[col] = out[col].clip(lo, hi)
    return out


@st.cache_resource
def load_artifact(path: str):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


st.title("⛅ Sistem Klasifikasi Jenis Cuaca (CRISP-DM)")
st.caption("Prediksi jenis cuaca (Rainy, Sunny, Cloudy, Snowy) berdasarkan parameter atmosfer & lokasi")

artifact = load_artifact(MODEL_PATH)

if artifact is None:
    st.error(
        f"File model `{MODEL_PATH}` tidak ditemukan di repository. "
        "Pastikan file `.joblib` hasil pelatihan di Google Colab sudah diunggah ke folder yang sama dengan `app.py` di GitHub."
    )
    st.stop()

feature_order = artifact.get("feature_order", [
    "Temperature", "Humidity", "Wind Speed", "Precipitation (%)",
    "Cloud Cover", "Atmospheric Pressure", "UV Index",
    "Season", "Visibility (km)", "Location"
])
cap_bounds = artifact.get("cap_bounds", {})
num_cols = artifact.get("num_cols", [
    "Temperature", "Humidity", "Wind Speed", "Precipitation (%)",
    "Atmospheric Pressure", "UV Index", "Visibility (km)"
])
cat_cols = artifact.get("cat_cols", ["Cloud Cover", "Season", "Location"])
ranges = artifact.get("feature_ranges", {})
cat_options = artifact.get("cat_options", {})
model_name = artifact.get("model_name", "Classification Pipeline")
test_acc = artifact.get("test_accuracy", None)

with st.sidebar:
    st.header("Informasi Model")
    st.write(f"**Model:** {model_name}")
    if test_acc is not None:
        st.write(f"**Test Accuracy:** {test_acc:.2%}")
    st.markdown("---")
    st.markdown(
        "**Catatan:** Aplikasi ini menggunakan *pipeline* praproses (*capping* outlier, "
        "*StandardScaler*, dan *One-Hot Encoding*) yang disimpan bersama model."
    )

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

        cloud_opts = cat_options.get("Cloud Cover", ["clear", "partly cloudy", "overcast", "cloudy"])
        cloud = st.selectbox("Cloud Cover", options=cloud_opts, index=0)

        season_opts = cat_options.get("Season", ["Spring", "Summer", "Autumn", "Winter"])
        default_season_idx = season_opts.index("Summer") if "Summer" in season_opts else 0
        season = st.selectbox("Season", options=season_opts, index=default_season_idx)

        loc_opts = cat_options.get("Location", ["inland", "mountain", "coastal"])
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
