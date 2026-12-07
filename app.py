import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
)

# ---------------------------------------------------------
# 1. Load Model Bundle
# ---------------------------------------------------------
@st.cache_resource
def load_bundle(path="churn_model_bundle.joblib"):
    return joblib.load(path)

try:
    bundle = load_bundle()
except Exception as e:
    st.error(f"Gagal memuat 'churn_model_bundle.joblib': {e}")
    st.stop()

model_name = bundle["model_name"]
model = bundle["model"]
threshold = float(bundle["threshold"])
is_hybrid = bool(bundle["is_hybrid"])
preprocessor = bundle["preprocessor"]
clust_features = bundle["clust_features"]
clust_scaler = bundle["clust_scaler"]
kmeans = bundle["kmeans"]
ohe_clust = bundle["ohe_clust"]
feature_columns = bundle["feature_columns"]

# ---------------------------------------------------------
# 2. Helper Function: Preprocessing & Prediction
# ---------------------------------------------------------
SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

def build_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    for col in SERVICE_COLS:
        if col != "PhoneService":
            df[col] = df[col].replace(
                {"No internet service": "No", "No phone service": "No"}
            )
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["TotalServices"] = df[SERVICE_COLS].apply(
        lambda r: sum(val == "Yes" for val in r), axis=1
    )
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )
    df["ChargeDiff"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]
    return df[feature_columns]

def predict_churn(raw_df: pd.DataFrame):
    X_feat = build_features(raw_df)
    X_proc = preprocessor.transform(X_feat)

    # Prediksi segmen cluster K-Means
    X_clust_scaled = clust_scaler.transform(X_feat[clust_features])
    clusters = kmeans.predict(X_clust_scaled)

    if is_hybrid:
        clust_ohe = ohe_clust.transform(clusters.reshape(-1, 1))
        X_final = np.hstack([X_proc, clust_ohe])
    else:
        X_final = X_proc

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_final)[:, 1]
    else:
        scores = model.decision_function(X_final)
        probs = 1 / (1 + np.exp(-scores))

    preds = (probs >= threshold).astype(int)
    return probs, preds, clusters

# ---------------------------------------------------------
# 3. UI Header & Sidebar
# ---------------------------------------------------------
st.title("📡 Telco Customer Churn Prediction App")
st.caption(
    f"Model Aktif: **{model_name}** | Optimal Threshold: **{threshold:.3f}** | "
    f"Mode Hybrid K-Means: **{'Ya' if is_hybrid else 'Tidak'}**"
)

with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.write(f"**Algoritma:** {model_name}")
    st.write(f"**Threshold Klasifikasi:** `{threshold:.3f}`")
    st.write(f"**Fitur Cluster (K=3):** {', '.join(clust_features)}")
    st.markdown("---")
    st.write("Aplikasi ini memprediksi risiko pelanggan berhenti berlangganan (*Churn*) dan mengelompokkan pelanggan ke dalam segmen K-Means.")

tab_single, tab_batch = st.tabs(["👤 Prediksi Individual", "📂 Prediksi Batch (CSV)"])

# ---------------------------------------------------------
# TAB 1: Prediksi Individual
# ---------------------------------------------------------
with tab_single:
    st.subheader("Input Data Pelanggan")

    with st.form("single_customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Profil Demografi**")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "Senior Citizen",
                options=[0, 1],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
            )
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])

            st.markdown("**Akun & Tagihan**")
            tenure = st.number_input("Tenure (Bulan)", min_value=0, max_value=120, value=12, step=1)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        with col2:
            st.markdown("**Layanan Telepon & Internet**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with col3:
            st.markdown("**Layanan Tambahan & Biaya**")
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=20000.0,
                value=float(tenure * 70.0),
                step=10.0,
            )

        submitted = st.form_submit_button("🔍 Prediksi Risiko Churn", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )

        probs, preds, clusters = predict_churn(input_data)
        prob_val = float(probs[0])
        pred_val = int(preds[0])
        cluster_val = int(clusters[0])

        st.markdown("---")
        st.subheader("Hasil Prediksi")

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas Churn", f"{prob_val * 100:.2f}%")
        m2.metric("Status Prediksi", "CHURN (Berisiko)" if pred_val == 1 else "TIDAK CHURN (Aman)")
        m3.metric("Segmen Pelanggan (K-Means)", f"Cluster {cluster_val}")

        if pred_val == 1:
            st.error(
                f"⚠️ **Peringatan Retensi:** Pelanggan ini diprediksi akan **Churn** "
                f"(probabilitas {prob_val*100:.2f}% ≥ threshold {threshold*100:.1f}%). "
                "Disarankan menawarkan kontrak jangka panjang atau promo retensi."
            )
        else:
            st.success(
                f"✅ **Pelanggan Stabil:** Pelanggan ini diprediksi **Tetap Bertahan** "
                f"(probabilitas churn {prob_val*100:.2f}% < threshold {threshold*100:.1f}%)."
            )

# ---------------------------------------------------------
# TAB 2: Prediksi Batch (CSV)
# ---------------------------------------------------------
with tab_batch:
    st.subheader("Upload Dataset Pelanggan (.csv)")
    st.write(
        "Unggah file CSV dengan struktur kolom seperti dataset Telco Customer Churn "
        "(`gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, dll.)."
    )

    uploaded_csv = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded_csv is not None:
        df_upload = pd.read_csv(uploaded_csv)
        st.write("Preview Data (5 baris pertama):", df_upload.head())

        if st.button("🚀 Jalankan Prediksi Batch"):
            try:
                probs, preds, clusters = predict_churn(df_upload)
                result_df = df_upload.copy()
                result_df["Cluster_KMeans"] = clusters
                result_df["Churn_Probability"] = np.round(probs, 4)
                result_df["Churn_Prediction"] = np.where(preds == 1, "Yes", "No")

                total_rows = len(result_df)
                churn_count = int((preds == 1).sum())
                churn_rate = (churn_count / total_rows) * 100 if total_rows > 0 else 0.0

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Pelanggan", f"{total_rows:,}")
                c2.metric("Prediksi Churn", f"{churn_count:,}")
                c3.metric("Persentase Prediksi Churn", f"{churn_rate:.2f}%")

                st.dataframe(result_df.head(20), use_container_width=True)

                csv_out = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Hasil Prediksi (CSV)",
                    data=csv_out,
                    file_name="hasil_prediksi_churn.csv",
                    mime="text/csv",
                )
            except KeyError as ke:
                st.error(f"Kolom wajib tidak ditemukan di file CSV: {ke}")
            except Exception as ex:
                st.error(f"Terjadi kesalahan saat memproses data: {ex}")
