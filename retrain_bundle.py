import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

# 1. Load & Cleaning Dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn_Binary"] = (df["Churn"] == "Yes").astype(int)

# 2. Feature Engineering
service_binary_cols = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]
df["TotalServices"] = df[service_binary_cols].apply(lambda r: sum(val == "Yes" for val in r), axis=1)
df["AvgMonthlySpend"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"])
df["ChargeDiff"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]

drop_cols = ["customerID", "Churn", "Churn_Binary"]
X = df.drop(columns=drop_cols)
y = df["Churn_Binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 3. Preprocessing
num_features = ["tenure", "MonthlyCharges", "TotalCharges", "TotalServices", "AvgMonthlySpend", "ChargeDiff"]
cat_features = [c for c in X.columns if c not in num_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ]
)
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# 4. K-Means Clustering (K=3)
clust_features = ["tenure", "MonthlyCharges", "TotalCharges", "TotalServices"]
clust_scaler = StandardScaler()
X_train_clust = clust_scaler.fit_transform(X_train[clust_features])
X_test_clust = clust_scaler.transform(X_test[clust_features])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train_clusters = kmeans.fit_predict(X_train_clust)
test_clusters = kmeans.predict(X_test_clust)

ohe_clust = OneHotEncoder(sparse_output=False)
train_clust_ohe = ohe_clust.fit_transform(train_clusters.reshape(-1, 1))
test_clust_ohe = ohe_clust.transform(test_clusters.reshape(-1, 1))

X_train_hybrid = np.hstack([X_train_proc, train_clust_ohe])
X_test_hybrid = np.hstack([X_test_proc, test_clust_ohe])

# 5. Train Tuned Gradient Boosting (Hybrid) & Cari Optimal Threshold
best_clf = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42,
)
best_clf.fit(X_train_hybrid, y_train)

probs_test = best_clf.predict_proba(X_test_hybrid)[:, 1]
thresholds = np.arange(0.20, 0.71, 0.01)
best_th = max(thresholds, key=lambda t: f1_score(y_test, (probs_test >= t).astype(int)))

# 6. Simpan Ulang Bundle yang Kompatibel dengan Laptop Lokal
bundle = {
    "model_name": "Tuned Gradient Boosting (Hybrid K-Means)",
    "model": best_clf,
    "threshold": float(best_th),
    "is_hybrid": True,
    "preprocessor": preprocessor,
    "clust_features": clust_features,
    "clust_scaler": clust_scaler,
    "kmeans": kmeans,
    "ohe_clust": ohe_clust,
    "feature_columns": list(X.columns),
}

joblib.dump(bundle, "churn_model_bundle.joblib")
print(f"Berhasil! Bundle baru disimpan (Threshold optimal: {best_th:.3f})")