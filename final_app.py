import gradio as gr
import numpy as np
import tensorflow as tf
import time
import pandas as pd
import socket
import threading
import matplotlib.pyplot as plt
import zipfile
import os

# --- 1. GLOBAL SETTINGS ---
RECORDING_TIME = 45 
SAMPLING_RATE = 128
SEQ_LENGTH = 128 # MUST match your CNN-LSTM training window (SEQ_LENGTH = 128)
signal_buffer = np.zeros(RECORDING_TIME * SAMPLING_RATE)

# Load AI Model
try:
    model = tf.keras.models.load_model("kaggle_drcam_model.h5")
    print("✅ AI Model Loaded Successfully")
except Exception as e:
    model = None
    print(f"⚠️ Model Load Failed: {e}")

# --- 2. WI-FI SERVER ---
def esp32_wifi_server():
    global signal_buffer
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    server_socket.bind(('0.0.0.0', 8080))
    server_socket.listen(1)
    while True:
        try:
            client, addr = server_socket.accept()
            print(f"✅ ESP32 Connected: {addr}")
            buffer = ""
            while True:
                data = client.recv(1024).decode('utf-8')
                if not data: break
                buffer += data
                lines = buffer.split('\n')
                for line in lines[:-1]:
                    try:
                        raw_val = float(line.strip())
                        # Solution B: Normalization and centering for ESP32 ADC (12-bit)
                        # Centering at 2048 helps remove DC offset for healthy patients
                        val = (raw_val - 2048) / 1000.0 
                        signal_buffer = np.roll(signal_buffer, -1)
                        signal_buffer[-1] = val
                    except: pass
                buffer = lines[-1]
        except: pass

threading.Thread(target=esp32_wifi_server, daemon=True).start()

# --- 3. EXPORT PACKAGE GENERATOR ---
def create_export_package(prob, status):
    # Create Visual Report using Matplotlib
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot final segment of EEG trace
    ax1.plot(signal_buffer[-640:], color='#2ea043')
    ax1.set_title(f"Final EEG Trace - Result: {status}")
    ax1.set_ylabel("Amplitude")
    
    # Plot Session Heatmap
    heatmap_matrix = signal_buffer.reshape(60, 96)
    im = ax2.imshow(heatmap_matrix, aspect='auto', cmap='viridis')
    ax2.set_title(f"Session Intensity (MCI Probability: {prob}%)")
    plt.colorbar(im, ax=ax2)
    
    img_path = "Diagnostic_Summary.png"
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close()

    # Create Raw CSV for clinical review
    csv_path = "Raw_EEG_Data.csv"
    pd.DataFrame({"Amplitude": signal_buffer}).to_csv(csv_path, index=False)

    # Wrap both into a ZIP archive
    zip_path = "NeuroGuard_Report_Package.zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        zipf.write(img_path)
        zipf.write(csv_path)
    
    return zip_path

# --- 4. DIAGNOSTIC LOGIC ---
def run_diagnostic():
    global signal_buffer
    signal_buffer.fill(0) # Clear old data for fresh recording
    
    # Initialize UI elements
    yield (
        pd.DataFrame({"Time": np.arange(100), "Amplitude": [0.0]*100}),
        gr.update(visible=False), 0, "### ⌛ Initializing EEG Stream...", 
        gr.update(value=0), gr.update(visible=False)
    )

    # Recording Phase (Progress updates live)
    start_time = time.time()
    while time.time() - start_time < RECORDING_TIME:
        elapsed = time.time() - start_time
        progress = int((elapsed / RECORDING_TIME) * 100)
        plot_df = pd.DataFrame({"Time": np.arange(100), "Amplitude": signal_buffer[-100:].astype(float)})
        
        yield (
            plot_df, gr.update(visible=False), progress, 
            f"### 🔴 RECORDING: {int(RECORDING_TIME - elapsed)}s remaining",
            gr.update(value=0), gr.update(visible=False)
        )
        time.sleep(0.1)

    # Classification Phase
    predictions = []
    if model:
        # Solution: Average 5 windows (128 samples each) to improve accuracy
        for i in range(5):
            idx_start = -SEQ_LENGTH - (i * 20)
            idx_end = - (i * 20) if i > 0 else None
            test_window = signal_buffer[idx_start:idx_end] if idx_end else signal_buffer[idx_start:]
            
            # Match model input shape: (Batch, Timesteps, Features)
            input_data = np.column_stack((test_window, test_window)).reshape(1, SEQ_LENGTH, 2)
            pred = float(model.predict(input_data, verbose=0)[0][0])
            predictions.append(pred)
            
    final_prob = np.mean(predictions) if predictions else 0.0
    final_perc = int(final_prob * 100)
    
    # Solution A: Apply 0.85 threshold to reduce false positives for healthy patients
    status = "⚠️ HIGH MCI RISK" if final_prob > 0.85 else "✅ NORMAL STATE"
    
    # Package results for download
    zip_report = create_export_package(final_perc, status)

    # Prepare Heatmap for UI display
    heatmap_data = signal_buffer.reshape(60, 96) 
    h_df = pd.DataFrame(heatmap_data).stack().reset_index()
    h_df.columns = ['Time_Block', 'Frequency_Bin', 'Intensity']
    
    yield (
        plot_df, gr.update(visible=True, value=h_df), 100,
        f"### {status}", gr.update(value=final_perc),
        gr.update(value=zip_report, visible=True) 
    )

# --- 5. INTERFACE (Gradio 6.0 compatible) ---
with gr.Blocks(title="NeuroGuard Diagnostic") as demo:
    gr.Markdown("# 🧠 NeuroGuard Diagnostic Portal")
    
    with gr.Row():
        with gr.Column(scale=2):
            eeg_plot = gr.LinePlot(x="Time", y="Amplitude", title="Live Stream (Fp1)", y_lim=[-3, 3])
            progress_bar = gr.Slider(label="Diagnostic Progress", minimum=0, maximum=100)
        
        with gr.Column(scale=1):
            mci_meter = gr.Label(label="MCI Probability Score (%)")
            status_msg = gr.Markdown("### Ready")
            start_btn = gr.Button("▶ BEGIN 45-SECOND DIAGNOSTIC", variant="primary")
            download_link = gr.File(label="📥 Download Report (ZIP)", visible=False)

    eeg_heatmap = gr.ScatterPlot(x="Frequency_Bin", y="Time_Block", color="Intensity", visible=False)

    start_btn.click(run_diagnostic, outputs=[eeg_plot, eeg_heatmap, progress_bar, status_msg, mci_meter, download_link])

if __name__ == "__main__":
    # Launch with soft theme for clinical appearance
    demo.launch(server_name="127.0.0.1", inbrowser=True, theme=gr.themes.Soft())