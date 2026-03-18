import numpy as np
from scipy.signal import butter, filtfilt

def preprocess_ecg_signal(signal):
    signal = np.array(signal)
    signal = (signal - np.mean(signal)) / np.std(signal)  # normalize

    # Bandpass filter between 0.5 Hz – 50 Hz
    fs = 256
    lowcut = 0.5
    highcut = 50.0
    b, a = butter(2, [lowcut / (fs / 2), highcut / (fs / 2)], btype='band')
    filtered = filtfilt(b, a, signal)

    # pad/trim to fixed length
    target_len = 1024
    if len(filtered) < target_len:
        filtered = np.pad(filtered, (0, target_len - len(filtered)))
    else:
        filtered = filtered[:target_len]

    return filtered
