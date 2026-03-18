import os
import numpy as np
import wfdb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# === Auto-detect base path ===
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MIT_BIH_PATH = os.path.join(BASE_DIR, "data", "datasets", "mit-bih-arrhythmia-database")
ECGID_PATH = os.path.join(BASE_DIR, "data", "datasets", "ecg-id-database-1.0.0")

# === Load MIT-BIH ECG signals ===
def load_mitbih_data(limit=10):
    X, y = [], []
    print("[INFO] Reading MIT-BIH dataset...")
    if not os.path.exists(MIT_BIH_PATH):
        raise FileNotFoundError(f"MIT-BIH path not found: {MIT_BIH_PATH}")

    records = [f.split(".")[0] for f in os.listdir(MIT_BIH_PATH) if f.endswith(".dat")]
    records = list(set(records))[:limit]

    for rec in records:
        try:
            record_path = os.path.join(MIT_BIH_PATH, rec)
            sig, fields = wfdb.rdsamp(record_path)
            X.append(sig[:, 0])  # Take first channel
            y.append("Arrhythmia")
        except Exception as e:
            print(f"[WARN] Skipping {rec}: {e}")
    return X, y

# === Load ECG-ID signals ===
def load_ecgid_data(limit=10):
    X, y = [], []
    print("[INFO] Reading ECG-ID dataset...")
    if not os.path.exists(ECGID_PATH):
        raise FileNotFoundError(f"ECG-ID path not found: {ECGID_PATH}")

    for person in os.listdir(ECGID_PATH)[:limit]:
        person_path = os.path.join(ECGID_PATH, person)
        if not os.path.isdir(person_path):
            continue
        for file in os.listdir(person_path):
            if file.endswith(".dat"):
                try:
                    rec_path = os.path.join(person_path, file.replace(".dat", ""))
                    sig, fields = wfdb.rdsamp(rec_path)
                    X.append(sig[:, 0])
                    y.append("Normal")
                except Exception as e:
                    print(f"[WARN] Skipping {file}: {e}")
    return X, y

# === Train ECG model ===
def train_ecg_model():
    X1, y1 = load_mitbih_data()
    X2, y2 = load_ecgid_data()

    X = X1 + X2
    y = y1 + y2

    if len(X) == 0:
        raise ValueError("No ECG samples found. Check dataset paths and file structure.")

    # Pad or truncate signals to equal length
    min_len = min(len(sig) for sig in X)
    X = np.array([sig[:min_len] for sig in X])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Model trained successfully (Accuracy: {acc*100:.2f}%)")

    # Save model
    model_dir = os.path.join(BASE_DIR, "models")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "ecg_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(le, os.path.join(model_dir, "label_encoder.pkl"))

    return model, scaler, le

if __name__ == "__main__":
    model, scaler, le = train_ecg_model()
