import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
import os

# --- 1. SETUP & CONFIGURATION ---
st.set_page_config(
    page_title="SkyShield Defense System", 
    layout="wide", 
    page_icon="🛡️",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS FOR PROFESSIONAL LOOK ---
st.markdown("""
<style>
    /* Main Background and Font */
    .stApp {
        background-color: #0e1117;
        font-family: 'Helvetica Neue', sans-serif;
    }
    
    /* Title Styling */
    h1 {
        color: #ffffff;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
    }
    
    /* --- CUSTOMIZING METRICS (Signal ID & Confidence) --- */
    [data-testid="stMetricContainer"] {
        background-color: #1a1c24;
        border-left: 4px solid #00d4ff;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
        padding: 10px 15px;
        border-radius: 5px;
    }
    [data-testid="stMetricLabel"] {
        color: #a0a0a0 !important;
        font-size: 14px !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    [data-testid="stMetricValue"] {
        color: #00d4ff !important;
        font-family: 'Courier New', monospace;
        font-weight: 700 !important;
        font-size: 28px !important;
    }
    
    /* Custom Containers */
    .st-emotion-cache-1r6slb0 {
        border: 1px solid #303030;
        border-radius: 10px;
        padding: 20px;
        background-color: #161920;
    }

    /* Buttons */
    .stButton>button {
        font-weight: bold;
        border-radius: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- MODEL DEFINITION (UPDATED TO MATCH HIGH-ACCURACY TRAINING) ---
class SkyShieldCNN(nn.Module):
    def __init__(self, num_classes):
        super(SkyShieldCNN, self).__init__()
        # UPDATED: Matches the larger architecture from training
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),  # Was 16, now 32
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Was 32, now 64
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # Was 64, now 128
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256), # Matches new layer size
            nn.ReLU(),
            nn.Dropout(0.3),               # Added Dropout layer
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

CLASSES = {
    0: "Background Noise",
    1: "WIFI Signal",
    2: "Bluetooth",
    3: "DJI Phantom (Drone)",
    4: "Parrot (Drone)",
    5: "Video Feed (Analog)",
    6: "Controller Signal"
}

# --- 2. LOAD RESOURCES (Cached) ---
@st.cache_resource
def load_system():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Check for Medium dataset first, then Mini, then Full
    possible_data_paths = [
        os.path.join(current_dir, 'data/medium_dataset.pt'),
        os.path.join(current_dir, 'data/mini_dataset.pt'),
        os.path.join(current_dir, 'data/dataset.pt')
    ]
    data_path = None
    for path in possible_data_paths:
        if os.path.exists(path):
            data_path = path
            break
            
    if not data_path:
        st.error("❌ Data not found! Check your data folder.")
        return None, None

    try:
        data = torch.load(data_path)
        if isinstance(data, dict):
            X_spec = data['x_spec'].float()
            X_iq = data['x_iq'].numpy()
            y = data['y'].long()
        else:
            st.error("❌ Unexpected data format.")
            return None, None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None
    
    possible_model_paths = [
        os.path.join(current_dir, 'models/skyshield_cnn.pth'),
        os.path.join(current_dir, 'src/../models/skyshield_cnn.pth')
    ]
    
    model_path = None
    for path in possible_model_paths:
        if os.path.exists(path):
            model_path = path
            break

    if not model_path:
        st.warning("⚠️ Model file not found. Running in DEMO mode.")
        model = None
    else:
        try:
            model = SkyShieldCNN(num_classes=7)
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            model.eval()
        except Exception as e:
            st.error(f"Error loading model architecture mismatch: {e}")
            return None, None
    
    return model, (X_spec, X_iq, y)

# --- 3. THE PROFESSIONAL DASHBOARD UI ---

# Header Section
st.markdown("# 🛡️ SkyShield Defense Interface")
st.markdown("### Autonomous RF Intrusion Detection & Classification System")
st.divider()

# Main Layout Structure
main_container = st.container()

with main_container:
    col_main, col_gap, col_stats = st.columns([3, 0.2, 1.2])

    # Load Resources
    model, dataset = load_system()
    if dataset is None:
        st.stop()
    X_spec, X_iq, y_labels = dataset

    # Session State
    if "running" not in st.session_state:
        st.session_state.running = False

    # --- LEFT COLUMN: Controls & Graph ---
    with col_main:
        st.subheader("📡 Live Sensor Feed (IQ Data)")
        c1, c2, c3 = st.columns([1, 1, 3])
        with c1:
            start_btn = st.button("▶ ARM SYSTEM", type="primary", use_container_width=True)
        with c2:
            stop_btn = st.button("⏹ DISARM", use_container_width=True)
        
        if start_btn: st.session_state.running = True
        if stop_btn: st.session_state.running = False
        
        graph_container = st.container(border=True)
        with graph_container:
            placeholder_graph = st.empty()

    # --- RIGHT COLUMN: Analysis & Stats ---
    with col_stats:
        st.subheader("🧠 AI Analysis Module")
        status_container = st.container(border=True)
        placeholder_status = status_container.empty()

        st.markdown("##### Signal Telemetry")
        placeholder_metrics = st.empty()
        
        st.divider()
        
        st.markdown("##### Tactical Response")
        response_container = st.container(border=True)
        placeholder_response = response_container.empty()

# --- 4. THE LIVE LOOP ---
placeholder_alert_banner = st.empty()

while st.session_state.running:
    # 1. Data Acquisition
    idx = np.random.randint(0, len(X_spec))
    signal_spec = X_spec[idx].unsqueeze(0)
    signal_iq = X_iq[idx]
    
    # 2. Inference
    if model:
        with torch.no_grad():
            outputs = model(signal_spec)
            probs = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probs, 1)
            pred_idx = predicted_class.item()
            conf_score = confidence.item() * 100
    else:
        pred_idx = np.random.randint(0, 7)
        conf_score = 85.0

    class_name = CLASSES.get(pred_idx, "Unknown")
    is_drone = pred_idx in [3, 4, 5, 6]
    
    # --- UPDATING THE UI ---
    
    # A. Graph
    with placeholder_graph:
        wave_slice = signal_iq[0, :400] 
        chart_df = pd.DataFrame(wave_slice, columns=["Amplitude"])
        st.line_chart(chart_df, color=["#00d4ff"], height=300)

    # B. Metrics
    with placeholder_metrics.container():
        m1, m2 = st.columns(2)
        m1.metric("Signal ID", f"#{idx:04d}")
        m2.metric("Confidence", f"{conf_score:.1f}%")

    # C. Status Panels
    if is_drone:
        placeholder_alert_banner.error(f"🚨 ALERT: UNIDENTIFIED AERIAL SYSTEM DETECTED [{class_name.upper()}]")
        placeholder_status.markdown(f":red[**STATUS: ACTIVE THREAT DETECTED**]")
        
        with placeholder_response.container():
            st.write(f"**Target Type:** {class_name}")
            st.markdown("**Recommened Action:** :red[INITIATE JAMMING SEQUENCE]")
            st.progress(conf_score/100, text="Threat Certainty Level")
    else:
        placeholder_alert_banner.success(f"✅ SYSTEM NORMAL: Monitoring active environment.")
        placeholder_status.markdown(f":green[**STATUS: ALL CLEAR**]")
        
        with placeholder_response.container():
            st.write(f"**Signal Classified:** {class_name}")
            st.markdown("**Action:** :green[CONTINUE MONITORING]")

    time.sleep(0.6)