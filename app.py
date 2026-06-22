import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras import models

# ---------------------------------------------------------
# UI PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="ISRO Exoplanet Verification Dashboard",
    page_icon="🛰️",
    layout="wide"
)

# Application paths
DATA_DIR = "data"
FEATURE_DIR = "features"
BLS_FEATURES_PATH = os.path.join(DATA_DIR, "bls_features.csv")
XGB_MODEL_PATH = "exoplanet_xgb_ensemble.pkl"
CNN_MODEL_PATH = "exoplanet_cnn_model.keras"

# ---------------------------------------------------------
# MISSION CONSOLE THEME
# ---------------------------------------------------------
# Palette: deep space navy background, instrument-panel slate,
# ISRO saffron for primary signal, signal cyan for telemetry,
# alert crimson for false positives.
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --bg-void:        #060911;
  --bg-panel:       #0E1422;
  --bg-panel-alt:   #121A2C;
  --line:           #1F2A40;
  --line-bright:    #2C3B57;
  --text-primary:   #E8EDF7;
  --text-secondary: #7E8BA3;
  --saffron:        #FF8A3D;
  --saffron-dim:     rgba(255, 138, 61, 0.12);
  --cyan:           #2DD4F4;
  --cyan-dim:       rgba(45, 212, 244, 0.10);
  --crimson:        #FF5C72;
  --crimson-dim:    rgba(255, 92, 114, 0.10);
}

/* ---- base canvas ---- */
.stApp {
  background:
    radial-gradient(ellipse 1200px 600px at 15% -10%, rgba(255,138,61,0.05), transparent 60%),
    radial-gradient(ellipse 1000px 800px at 100% 10%, rgba(45,212,244,0.05), transparent 55%),
    var(--bg-void);
  font-family: 'Inter', sans-serif;
}
.block-container { padding-top: 2rem; max-width: 1400px; }

/* hide default streamlit chrome we don't want */
#MainMenu, footer, header { visibility: hidden; }

/* ---- headline block ---- */
.console-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  letter-spacing: 0.18em;
  color: var(--cyan);
  text-transform: uppercase;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.console-eyebrow::before {
  content: "";
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--cyan);
  box-shadow: 0 0 8px var(--cyan);
  animation: pulse-dot 2.2s ease-in-out infinite;
}
@keyframes pulse-dot {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.35; }
}
.main-header {
  font-family: 'Inter', sans-serif;
  font-size: 38px;
  font-weight: 800;
  letter-spacing: -0.01em;
  color: var(--text-primary);
  margin-bottom: 4px;
  line-height: 1.15;
}
.main-header span { color: var(--saffron); }
.sub-header {
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px;
  color: var(--text-secondary);
  margin-bottom: 28px;
  letter-spacing: 0.02em;
}
.header-rule {
  height: 1px;
  background: linear-gradient(90deg, var(--line-bright), transparent 75%);
  margin-bottom: 30px;
}

/* ---- section labels ---- */
.panel-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--text-secondary);
  border-left: 2px solid var(--saffron);
  padding-left: 10px;
  margin: 4px 0 16px 0;
}
.panel-label.alt { border-left-color: var(--cyan); }

/* ---- metric / telemetry cards ---- */
.card-metric {
  background: var(--bg-panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px 18px;
  position: relative;
  overflow: hidden;
}
.card-metric::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--cyan), transparent 70%);
}
.card-metric .metric-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-secondary);
  margin-bottom: 8px;
  display: block;
}
.card-metric .metric-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 24px;
  font-weight: 600;
  color: var(--cyan);
  letter-spacing: -0.01em;
}
.card-metric .metric-unit {
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px;
  color: var(--text-secondary);
  margin-left: 4px;
}

/* ---- catalog metadata block ---- */
.meta-block {
  background: var(--bg-panel-alt);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px 18px;
  margin-top: 4px;
}
.meta-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12.5px;
  padding: 7px 0;
  border-bottom: 1px solid var(--line);
}
.meta-row:last-child { border-bottom: none; }
.meta-key { color: var(--text-secondary); letter-spacing: 0.03em; }
.meta-val { color: var(--text-primary); font-weight: 600; text-align: right; }
.tag-confirmed {
  background: var(--saffron-dim); color: var(--saffron);
  padding: 2px 8px; border-radius: 4px; font-size: 11px;
}
.tag-noise {
  background: rgba(126,139,163,0.12); color: var(--text-secondary);
  padding: 2px 8px; border-radius: 4px; font-size: 11px;
}

/* ---- verdict panel : the signature element ---- */
.verdict-panel {
  border-radius: 12px;
  padding: 28px 30px;
  position: relative;
  overflow: hidden;
  margin-bottom: 6px;
  border: 1px solid;
}
.verdict-panel.positive {
  background: linear-gradient(135deg, rgba(255,138,61,0.10), rgba(14,20,34,0.4));
  border-color: rgba(255,138,61,0.35);
}
.verdict-panel.negative {
  background: linear-gradient(135deg, rgba(255,92,114,0.08), rgba(14,20,34,0.4));
  border-color: rgba(255,92,114,0.3);
}
.verdict-row { display: flex; align-items: center; gap: 22px; }
.verdict-ring {
  width: 64px; height: 64px;
  border-radius: 50%;
  flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 26px;
  position: relative;
}
.verdict-ring.positive {
  background: radial-gradient(circle, rgba(255,138,61,0.18), transparent 70%);
  border: 2px solid var(--saffron);
  box-shadow: 0 0 22px rgba(255,138,61,0.35);
}
.verdict-ring.negative {
  background: radial-gradient(circle, rgba(255,92,114,0.15), transparent 70%);
  border: 2px solid var(--crimson);
  box-shadow: 0 0 22px rgba(255,92,114,0.25);
}
.verdict-text-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 4px;
}
.verdict-text-eyebrow.positive { color: var(--saffron); }
.verdict-text-eyebrow.negative { color: var(--crimson); }
.verdict-title {
  font-family: 'Inter', sans-serif;
  font-size: 22px;
  font-weight: 800;
  color: var(--text-primary);
  margin-bottom: 6px;
  line-height: 1.2;
}
.verdict-confidence {
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px;
  color: var(--text-secondary);
}
.verdict-confidence b { color: var(--text-primary); }

.validation-caption {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--line);
  color: var(--text-secondary);
  display: flex; align-items: center; gap: 8px;
}
.validation-caption.match { color: #6FE3A6; }
.validation-caption.mismatch { color: var(--crimson); }

/* ---- probability bars (replacing default bar_chart) ---- */
.prob-wrap { margin-top: 6px; }
.prob-row { margin-bottom: 14px; }
.prob-row-head {
  display: flex; justify-content: space-between;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  margin-bottom: 6px;
}
.prob-row-head .lbl { color: var(--text-secondary); letter-spacing: 0.02em; }
.prob-row-head .val { color: var(--text-primary); font-weight: 600; }
.prob-track {
  height: 8px;
  background: var(--bg-panel-alt);
  border: 1px solid var(--line);
  border-radius: 4px;
  overflow: hidden;
}
.prob-fill { height: 100%; border-radius: 4px; }
.prob-fill.cyan { background: linear-gradient(90deg, #1B9DBD, var(--cyan)); }
.prob-fill.saffron { background: linear-gradient(90deg, #D9601E, var(--saffron)); }

/* ---- streamlit widget restyling ---- */
section[data-testid="stSidebar"] { background: var(--bg-panel); }

div[data-baseweb="select"] > div {
  background-color: var(--bg-panel) !important;
  border-color: var(--line-bright) !important;
  font-family: 'JetBrains Mono', monospace;
}
div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 11.5px !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  color: var(--text-secondary) !important;
}
div[data-testid="stNumberInput"] input {
  font-family: 'JetBrains Mono', monospace !important;
  background-color: var(--bg-panel) !important;
  border-color: var(--line-bright) !important;
  color: var(--text-primary) !important;
}

div[data-testid="stAlert"] { display: none !important; } /* using custom alert blocks instead */

hr { border-color: var(--line) !important; }

.stSpinner > div { font-family: 'JetBrains Mono', monospace; color: var(--cyan) !important; }

/* subtle scrollbar */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: var(--bg-void); }
::-webkit-scrollbar-thumb { background: var(--line-bright); border-radius: 4px; }
</style>
""")

# ---------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------
@st.cache_data
def load_extracted_features():
    if not os.path.exists(BLS_FEATURES_PATH):
        return None
    return pd.read_csv(BLS_FEATURES_PATH)

@st.cache_resource
def load_trained_booster():
    if os.path.exists(XGB_MODEL_PATH):
        with open(XGB_MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

@st.cache_resource
def load_cnn_extractor():
    if not os.path.exists(CNN_MODEL_PATH):
        return None
    cnn = models.load_model(CNN_MODEL_PATH, compile=False)
    extractor = models.Model(
        inputs=cnn.input,
        outputs=cnn.get_layer('deep_features_layer').output
    )
    return extractor

# Load all resources
features_df = load_extracted_features()
xgb_network = load_trained_booster()
cnn_extractor = load_cnn_extractor()

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.html("""
<div class="console-eyebrow">LIVE INFERENCE LINK &middot; CNN&thinsp;+&thinsp;XGBOOST ENSEMBLE</div>
<div class="main-header">🛰️ ISRO Exoplanet <span>Verification</span> Console</div>
<div class="sub-header">TRANSIT SIGNAL CLASSIFICATION &middot; BLS TELEMETRY &middot; PRODUCTION INFERENCE CLIENT</div>
<div class="header-rule"></div>
""")

# ---------------------------------------------------------
# GUARDRAILS
# ---------------------------------------------------------
if xgb_network is None:
    st.html(f"""
    <div class="verdict-panel negative">
      <div class="verdict-text-eyebrow negative">SYSTEM FAULT</div>
      <div class="verdict-title">XGBoost ensemble not found</div>
      <div class="verdict-confidence">Expected at <b>{XGB_MODEL_PATH}</b> — run train.py before launching this console.</div>
    </div>
    """)
    st.stop()

if cnn_extractor is None:
    st.html(f"""
    <div class="verdict-panel negative">
      <div class="verdict-text-eyebrow negative">SYSTEM FAULT</div>
      <div class="verdict-title">CNN feature extractor not found</div>
      <div class="verdict-confidence">Expected at <b>{CNN_MODEL_PATH}</b> — run train.py before launching this console.</div>
    </div>
    """)
    st.stop()

# ---------------------------------------------------------
# FRONTEND INTERFACE
# ---------------------------------------------------------
col_control, col_display = st.columns([1, 2], gap="large")

with col_control:
    st.html('<div class="panel-label">Mission Control Panel</div>')

    if features_df is not None:
        st.write("Select a target from the processed database:")
        target_ids = features_df['tic_id'].unique()
        selected_id = st.selectbox("Target TIC ID Selection:", target_ids)

        target_data = features_df[features_df['tic_id'] == selected_id].iloc[0]
        ground_truth = int(target_data['label'])

        bls_features = features_df[features_df['tic_id'] == selected_id].drop(
            columns=['tic_id', 'label']
        ).values.astype(np.float32)

        truth_tag = (
            '<span class="tag-confirmed">CONFIRMED EXOPLANET (1)</span>'
            if ground_truth == 1
            else '<span class="tag-noise">ASTROPHYSICAL NOISE / EB (0)</span>'
        )
        st.html(f"""
        <div class="meta-block">
          <div class="meta-row"><span class="meta-key">TARGET SOURCE</span><span class="meta-val">TIC {selected_id}</span></div>
          <div class="meta-row"><span class="meta-key">NASA BASELINE</span><span class="meta-val">{truth_tag}</span></div>
        </div>
        """)

    else:
        st.html("""
        <div class="verdict-panel negative" style="padding:18px 20px; margin-bottom:18px;">
          <div class="verdict-text-eyebrow negative">DATA LINK DOWN</div>
          <div class="verdict-confidence">'data/bls_features.csv' not detected — running in Manual Entry Mode.</div>
        </div>
        """)
        selected_id = None
        ground_truth = None

        period   = st.number_input("Orbital Period (Days):",   min_value=0.1, max_value=500.0, value=10.0)
        snr      = st.number_input("Transit Signal SNR:",       min_value=0.0, max_value=100.0, value=15.0)
        duration = st.number_input("Transit Duration (Hours):", min_value=0.1, max_value=24.0,  value=3.5)

        bls_features = np.zeros((1, 25), dtype=np.float32)
        bls_features[0, 0] = period
        bls_features[0, 1] = snr
        bls_features[0, 2] = duration
        target_data = {"bls_period": period, "bls_depth_snr": snr, "bls_duration": duration}

with col_display:
    st.html('<div class="panel-label alt">Box Least Squares (BLS) Telemetry Signatures</div>')

    m1, m2, m3 = st.columns(3)
    with m1:
        st.html(f'''<div class="card-metric"><span class="metric-label">Orbital Period</span>
            <span class="metric-value">{target_data["bls_period"]:.4f}</span><span class="metric-unit">days</span></div>''')
    with m2:
        st.html(f'''<div class="card-metric"><span class="metric-label">Transit Signal SNR</span>
            <span class="metric-value">{target_data["bls_depth_snr"]:.2f}</span></div>''')
    with m3:
        st.html(f'''<div class="card-metric"><span class="metric-label">Transit Duration</span>
            <span class="metric-value">{target_data["bls_duration"]:.4f}</span><span class="metric-unit">hrs</span></div>''')

    st.html('<div style="height:28px"></div>')
    st.html('<div class="panel-label">Real-Time Model Inference Analysis</div>')

    try:
        if selected_id is not None:
            g_path = os.path.join(FEATURE_DIR, f"{selected_id}_global.npy")
            l_path = os.path.join(FEATURE_DIR, f"{selected_id}_local.npy")

            if not os.path.exists(g_path) or not os.path.exists(l_path):
                st.html(f"""
                <div class="verdict-panel negative">
                  <div class="verdict-text-eyebrow negative">FEATURE LINK FAULT</div>
                  <div class="verdict-title">Light-curve arrays not found</div>
                  <div class="verdict-confidence">Expected for TIC {selected_id} in <b>'{FEATURE_DIR}/'</b>.</div>
                </div>
                """)
                st.stop()

            global_view = np.load(g_path).astype(np.float32).reshape(1, 2001, 1)
            local_view  = np.load(l_path).astype(np.float32).reshape(1, 201, 1)
        else:
            global_view = np.zeros((1, 2001, 1), dtype=np.float32)
            local_view  = np.zeros((1, 201,  1), dtype=np.float32)

        with st.spinner("Extracting CNN latent embeddings..."):
            deep_features = cnn_extractor.predict([global_view, local_view], verbose=0)

        full_input = np.hstack([deep_features, bls_features])

        final_prediction         = xgb_network.predict(full_input)[0]
        prediction_probabilities = xgb_network.predict_proba(full_input)[0]
        model_confidence         = prediction_probabilities[final_prediction] * 100

        if final_prediction == 1:
            verdict_html = f"""
            <div class="verdict-panel positive">
              <div class="verdict-row">
                <div class="verdict-ring positive">🪐</div>
                <div>
                  <div class="verdict-text-eyebrow positive">VERDICT</div>
                  <div class="verdict-title">Verified Exoplanet Candidate</div>
                  <div class="verdict-confidence">Ensemble confidence <b>{model_confidence:.2f}%</b></div>
                </div>
              </div>
            """
        else:
            verdict_html = f"""
            <div class="verdict-panel negative">
              <div class="verdict-row">
                <div class="verdict-ring negative">✕</div>
                <div>
                  <div class="verdict-text-eyebrow negative">VERDICT</div>
                  <div class="verdict-title">Classified as False Positive / Noise</div>
                  <div class="verdict-confidence">Ensemble confidence <b>{model_confidence:.2f}%</b></div>
                </div>
              </div>
            """

        if ground_truth is not None:
            if final_prediction == ground_truth:
                verdict_html += '<div class="validation-caption match">✓ Prediction matches NASA baseline truth record</div>'
            else:
                verdict_html += '<div class="validation-caption mismatch">⚠ Discrepancy identified against validation metadata</div>'

        verdict_html += "</div>"
        st.html(verdict_html)

        st.html('<div style="height:10px"></div>')
        st.html('<div class="panel-label alt">Confidence Breakdown</div>')

        noise_pct = prediction_probabilities[0] * 100
        planet_pct = prediction_probabilities[1] * 100
        st.html(f"""
        <div class="prob-wrap">
          <div class="prob-row">
            <div class="prob-row-head"><span class="lbl">NOISE / FALSE POSITIVE</span><span class="val">{noise_pct:.1f}%</span></div>
            <div class="prob-track"><div class="prob-fill cyan" style="width:{noise_pct}%"></div></div>
          </div>
          <div class="prob-row">
            <div class="prob-row-head"><span class="lbl">EXOPLANET CANDIDATE</span><span class="val">{planet_pct:.1f}%</span></div>
            <div class="prob-track"><div class="prob-fill saffron" style="width:{planet_pct}%"></div></div>
          </div>
        </div>
        """)

    except Exception as e:
        st.html(f"""
        <div class="verdict-panel negative">
          <div class="verdict-text-eyebrow negative">INFERENCE ERROR</div>
          <div class="verdict-confidence">{str(e)}</div>
        </div>
        """)