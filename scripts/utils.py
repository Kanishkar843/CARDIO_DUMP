# scripts/utils.py
import os
import numpy as np
from datetime import datetime
from typing import Sequence, Union

def ensure_dir(path: str) -> None:
    """Ensure that a directory exists; create it if it doesn't."""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def log_message(message: str, logfile: str = "logs/system.log") -> None:
    """Append a timestamped log message to the specified logfile."""
    ensure_dir(os.path.dirname(logfile))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")
    except Exception as e:
        print(f"⚠️ Logging failed: {e}")

def normalize_signal(signal: Sequence[Union[int, float]]) -> np.ndarray:
    """Normalize a numeric signal to zero mean and unit variance."""
    arr = np.asarray(signal, dtype=np.float32)
    std = np.std(arr)
    if std == 0:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std

def moving_average(signal: Sequence[Union[int, float]], window: int = 5) -> np.ndarray:
    """Compute the moving average of a signal using a fixed-size window."""
    arr = np.asarray(signal, dtype=np.float32)
    if window < 1:
        raise ValueError("Window size must be >= 1.")
    return np.convolve(arr, np.ones(window) / window, mode="valid")

if __name__ == "__main__":
    # Quick test
    test_signal = [1, 2, 3, 4, 5, 6]
    print("Normalized:", normalize_signal(test_signal))
    print("Smoothed:", moving_average(test_signal, window=3))
    log_message("✅ Utility functions tested successfully.")
