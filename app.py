import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import numpy as np
import serial
import threading
import time
from collections import deque

# Globals (thread-safe deque!)
data_deque = deque(maxlen=5000)
times_deque = deque(maxlen=5000)
current_hr = 72.0
last_real_time = 0.0
real_counter = 0
ser = None
lock = threading.Lock()

def generate_ecg(t, f0):
    """Hyper-realistic ECG: P-Q-R-S-T Gaussians + baseline wander + noise."""
    T = 1 / f0
    phase = 2 * np.pi * (t % T) / T
    
    # P wave
    p = 1.2 * np.exp( -((phase - 0.14)**2) / (2 * 0.13**2) )
    # Q
    q = -3.0 * np.exp( -((phase - 0.29)**2) / (2 * 0.04**2) )
    # R
    r = 2.4 * np.exp( -((phase - 0.31)**2) / (2 * 0.06**2) )
    # S
    s = -0.8 * np.exp( -((phase - 0.36)**2) / (2 * 0.12**2) )
    # T
    tw = 0.75 * np.exp( -((phase - 0.60)**2) / (2 * 0.25**2) )
    
    baseline = 0.05 * np.sin(phase) + 0.015 * np.sin(5 * phase)
    ecg = (p + q + r + s + tw + baseline) * 0.8  # Peak ~1mV
    return ecg

def serial_reader():
    """Always-on reader: Appends real data if available."""
    global ser, last_real_time, real_counter
    try:
        ser = serial.Serial('COM17', baudrate=115200, timeout=0.1)
        print("✅ Connected to COM17 @ 115200 baud")
    except Exception as e:
        print(f"❌ COM17 failed ({e}). Pure SIM mode.")
        return
    
    while True:
        try:
            if ser.in_waiting:
                line = ser.readline().decode('utf-8', errors='ignore').rstrip()
                if line:
                    val = float(line)
                    data_deque.append(val)
                    times_deque.append(time.time())
                    with lock:
                        real_counter += 1
                        last_real_time = time.time()
            time.sleep(0.001)
        except:
            time.sleep(0.1)

def generator():
    """SIM fallback: Realistic ECG @ 360Hz."""
    global current_hr, last_real_time, real_counter
    fs, dt, t = 360.0, 1 / 360.0, 0.0
    while True:
        with lock:
            now = time.time()
            recent_real = (real_counter > 20) and (now - last_real_time < 2.0)
        if recent_real:
            time.sleep(0.1)
            continue
        
        f0 = current_hr / 60.0
        val = generate_ecg(t, f0) + 0.008 * np.random.randn()
        data_deque.append(val)
        times_deque.append(time.time())
        t += dt
        time.sleep(dt)

# DASH APP
app = dash.Dash(__name__)
app.layout = html.Div([
    html.H1(id='title'),
    dcc.Graph(id='ecg-plot'),
    html.Div(id='mode-info', style={'fontSize': '24px', 'margin': '20px'}),
    html.Div([
        html.Label("💓 Heart Rate (bpm): ", style={'fontSize': '18px'}),
        dcc.Slider(id='hr-slider', min=40, max=200, value=72, step=1,
                   tooltip={'placement': 'bottom', 'always_visible': True})
    ], id='hr-control', style={'margin': '20px'}),
    dcc.Interval(id='update-interval', interval=200, n_intervals=0),
    html.Div(id='hr-update', style={'display': 'none'})
])

@app.callback(
    [Output('ecg-plot', 'figure'),
     Output('title', 'children'),
     Output('mode-info', 'children'),
     Output('hr-control', 'style')],
    [Input('update-interval', 'n_intervals')]
)
def update_plot(n):
    fig = go.Figure()
    if len(data_deque) > 0:
        N = min(2500, len(data_deque))
        x = list(times_deque)[-N:]
        y = list(data_deque)[-N:]
        x_rel = (np.array(x) - np.array(x)[0]) * 1000  # ms
        fig.add_trace(go.Scatter(x=x_rel, y=y, mode='lines',
                                 line=dict(color='limegreen', width=1)))
        fig.update_xaxes(title='Time (ms)')
        fig.update_yaxes(title='Voltage (mV)')
    fig.update_layout(height=500, showlegend=False, template='plotly_dark')
    
    now = time.time()
    with lock:
        is_recent_real = (real_counter > 20) and (now - last_real_time < 3.0)
    title = '🔬 Live ECG Monitor - COM17 Auto-Stream'
    mode_info = f"{'🟢 LIVE REAL ECG' if is_recent_real else '🔵 ULTRA-REAL SIM'}  |  💓 {current_hr:.0f} BPM"
    hr_style = {'margin': '20px'} if not is_recent_real else {'display': 'none'}
    
    return fig, title, mode_info, hr_style

@app.callback(Output('hr-update', 'children'), [Input('hr-slider', 'value')], prevent_initial_call=True)
def send_hr_to_com17(value):
    global current_hr, ser
    current_hr = float(value)
    if ser:
        try:
            ser.reset_input_buffer()
            ser.write(f"HR:{int(value)}\n".encode('utf-8'))
            print(f"📡 Sent 'HR:{value}' → COM17 (device will adapt!)")
        except Exception as e:
            print(f"Send failed: {e}")
    return ''

if __name__ == '__main__':
    threading.Thread(target=serial_reader, daemon=True).start()
    threading.Thread(target=generator, daemon=True).start()
    print("🌐 Server starting... Open http://0.0.0.0:8050")
    app.run(host='0.0.0.0', port=8050, debug=False)