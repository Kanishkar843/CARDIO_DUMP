import os
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from train_model import train_ecg_model

MODEL_DIR = "../models"
LIVE_FILE = "live_record.txt"

def load_model():
    model_path = os.path.join(MODEL_DIR, "ecg_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

    if os.path.exists(model_path):
        print("✅ Using saved model from disk.")
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        le = joblib.load(le_path)
    else:
        print("⚙️ No saved model found — training a new one...")
        model, scaler, le = train_ecg_model()

    return model, scaler, le


def load_live_ecg(file_path=LIVE_FILE):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found! Please record ECG first.")
    
    with open(file_path, "r") as f:
        data = [float(x.strip()) for x in f.readlines() if x.strip()]

    print(f"📈 Loaded {len(data)} ECG samples from {file_path}")
    return np.array(data)


def preprocess_signal(signal, scaler, target_len=256):
    """Pad or truncate the ECG signal and scale it."""
    signal = np.array(signal)
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]

    signal = signal.reshape(1, -1)
    signal = scaler.transform(signal)
    return signal


def classify_live_signal():
    model, scaler, le = load_model()
    signal = load_live_ecg()

    X = preprocess_signal(signal, scaler, target_len=10000)

    y_pred = model.predict(X)
    label = le.inverse_transform(y_pred)[0]

    print(f"❤️ Predicted heart state: {label}")


if __name__ == "__main__":
    classify_live_signal()
