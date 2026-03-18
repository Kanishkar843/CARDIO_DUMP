"""
live_ecg_visualizer.py
Efficient real-time ECG visualizer with green theme using PyQtGraph.
Receives ASCII data from Arduino formatted as: S,<ms>,<value>
"""

import serial
import time
from collections import deque
import numpy as np
import pyqtgraph as pg

# --- Auto import PyQt backend ---
try:
    from PyQt5 import QtWidgets, QtCore
except ImportError:
    try:
        from PyQt6 import QtWidgets, QtCore
    except ImportError:
        from pyqtgraph.Qt import QtWidgets, QtCore

# ------------------------------
# Configuration
# ------------------------------
SERIAL_PORT = "COM17"        # ✅ Change this
BAUD_RATE = 115200
REFRESH_INTERVAL_MS = 15     # Lower = smoother
MAX_POINTS = 2000            # Number of visible samples
PLOT_COLOR = 'lime'          # ECG trace color
BG_COLOR = 'black'
SMOOTH_ALPHA = 0.1           # Line smoothing

# ------------------------------
# Initialize Serial
# ------------------------------
try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
    print(f"✅ Connected to {SERIAL_PORT}")
    time.sleep(2)
except Exception as e:
    print(f"❌ Serial connection failed: {e}")
    exit()

# ------------------------------
# PyQtGraph Setup
# ------------------------------
app = QtWidgets.QApplication([])
pg.setConfigOptions(antialias=True)

win = pg.GraphicsLayoutWidget(title="💚 Live ECG Monitor")
win.resize(1100, 600)
win.setBackground(BG_COLOR)

plot = win.addPlot(title="Real-Time ECG Signal")
plot.showGrid(x=True, y=True, alpha=0.3)
plot.setLabel('left', 'Amplitude (a.u.)', color='w')
plot.setLabel('bottom', 'Time (samples)', color='w')
plot.getAxis('left').setPen(pg.mkPen('gray'))
plot.getAxis('bottom').setPen(pg.mkPen('gray'))
plot.setYRange(1800, 2300)

curve = plot.plot(pen=pg.mkPen(PLOT_COLOR, width=2))
status = pg.TextItem(text="Initializing...", color='y', anchor=(1, 1))
plot.addItem(status)

# ------------------------------
# Buffers & Variables
# ------------------------------
ecg_buffer = deque(maxlen=MAX_POINTS)
smoothed_value = None
last_update = time.time()

# ------------------------------
# Update Function
# ------------------------------
def update():
    global smoothed_value, last_update

    try:
        # Read and decode a line from serial
        line = ser.readline().decode(errors='ignore').strip()
        if not line.startswith("S,"):
            return

        parts = line.split(',')
        if len(parts) != 3:
            return

        _, t_ms, val = parts
        val = float(val)

        # Simple smoothing for visual stability
        if smoothed_value is None:
            smoothed_value = val
        smoothed_value = SMOOTH_ALPHA * val + (1 - SMOOTH_ALPHA) * smoothed_value

        # Append to buffer
        ecg_buffer.append(smoothed_value)

        # Efficient single-line redraw
        curve.setData(np.fromiter(ecg_buffer, dtype=float))

        # Update overlay text occasionally
        if time.time() - last_update > 0.5:
            last_update = time.time()
            status.setText(f"Streaming ECG | {t_ms} ms | {len(ecg_buffer)} samples")
            status.setPos(len(ecg_buffer), max(ecg_buffer) + 15)

    except Exception:
        pass

# ------------------------------
# Start GUI Loop
# ------------------------------
timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(REFRESH_INTERVAL_MS)

print("💚 ECG Visualization Started...")
win.show()
app.exec()
