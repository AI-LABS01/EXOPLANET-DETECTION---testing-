import os
import numpy as np
import pandas as pd
import lightkurve as lk
from stepD_bls_dualview import process_one, DATA_DIR, CLEAN_DIR, BLS_FEATURES_PATH

# Ensure pipeline directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

# 1. DEFINE KNOWN NASA KEPLER TARGETS (Confirmed Planets vs. False Positives/Noise)
target_catalog = [
    # --- TRUE EXOPLANET CANDIDATES (Label 1) ---
    {"tic_id": 11442793, "label": 1},  # Kepler-90
    {"tic_id": 6491389,  "label": 1},  # Kepler-22
    {"tic_id": 10666592, "label": 1},  # Kepler-452
    {"tic_id": 3110271,  "label": 1},  # Kepler-4
    {"tic_id": 3121544,  "label": 1},  # Kepler-5
    {"tic_id": 3244243,  "label": 1},  # Kepler-6
    {"tic_id": 11821035, "label": 1},  # Kepler-7
    {"tic_id": 6922244,  "label": 1},  # Kepler-8
    {"tic_id": 5773345,  "label": 1},  # Kepler-11
    {"tic_id": 4862652,  "label": 1},  # Kepler-14
    {"tic_id": 11413009, "label": 1},  # Kepler-16
    {"tic_id": 10354126, "label": 1},  # Kepler-20
    {"tic_id": 11554435, "label": 1},  # Kepler-21
    {"tic_id": 4139816,  "label": 1},  # Kepler-23
    {"tic_id": 6185444,  "label": 1},  # Kepler-24
    
    # --- ASTROPHYSICAL FALSE POSITIVES / ECLIPSING BINARIES / NOISE (Label 0) ---
    {"tic_id": 8345595,  "label": 0},  # Blended Eclipsing Binary
    {"tic_id": 11853905, "label": 0},  # Heavy Instrument Anomaly background
    {"tic_id": 5511000,  "label": 0},  # Variable Star background flare
    {"tic_id": 8462852,  "label": 0},  # Tabby's Star (Irregular dust dimming anomaly)
    {"tic_id": 8919104,  "label": 0},  # Grazing Eclipsing Binary 
    {"tic_id": 10855535, "label": 0},  # Highly active background star noise
    {"tic_id": 2441133,  "label": 0},  # Known false alarm threshold crossing
    {"tic_id": 6678383,  "label": 0},  # Background eclipsing secondary signal
    {"tic_id": 5088536,  "label": 0},  # Stellar spot modulation signature
    {"tic_id": 9710326,  "label": 0},  # Sudden pixel sensitivity drop-off Anomaly
    {"tic_id": 6185152,  "label": 0},  # Non-periodic photometric jitter
    {"tic_id": 3424541,  "label": 0},  # Instrument jitter artifact
    {"tic_id": 2304168,  "label": 0},  # Centroid motion drift error
    {"tic_id": 1026474,  "label": 0},  # Background cosmic ray injection event
    {"tic_id": 757022,   "label": 0}   # Rapidly rotating variable star profile
]

def fetch_and_build_pipeline():
    print("🛰️ Opening secure telemetry downlink to NASA MAST Archives...")
    rows = []
    manifest_rows = []

    for item in target_catalog:
        tic_id = item["tic_id"]
        label = item["label"]
        target_name = f"KIC {tic_id}"
        clean_csv_path = os.path.join(CLEAN_DIR, f"{tic_id}.csv")
        
        # --- ROBUST LOCAL DISK CACHE CHECK ---
        if os.path.exists(clean_csv_path):
            print(f"\n📦 Local Cache Hit for {target_name}. Loading file from disk...")
            try:
                df = pd.read_csv(clean_csv_path)
                time = df["time"].values
                flux = df["flux"].values
            except Exception as cache_err:
                print(f"⚠️ Cache file corrupted, re-scheduling download: {cache_err}")
                os.remove(clean_csv_path)
                search_result = [] # forces download route below
        else:
            print(f"\n📥 Cache Miss. Querying NASA Archive for {target_name}...")
            try:
                search_result = lk.search_lightcurve(target_name, mission="Kepler", author="Kepler")
            except Exception as net_err:
                print(f"❌ Network lookup timeout for {target_name}: {net_err}")
                manifest_rows.append({"tic_id": tic_id, "label": label, "status": "failed"})
                continue

        # --- DOWNLOAD LOGIC (ONLY RUNS IF CACHE IS MISSING) ---
        if not os.path.exists(clean_csv_path):
            if len(search_result) == 0:
                print(f"⚠️ Target {target_name} not available in public sector quarters.")
                continue
            try:
                print(f"📥 Downloading FITS telemetry matrix for {target_name}...")
                lc = search_result[0].download()
                lc = lc.remove_nans().normalize()
                
                time = np.array(lc.time.value)
                flux = np.array(lc.flux.value)
                
                # Save immediately to prevent downloading this star ever again
                pd.DataFrame({"time": time, "flux": flux}).to_csv(clean_csv_path, index=False)
                print(f"💾 Cached clean time-series telemetry to {clean_csv_path}")
            except Exception as e:
                print(f"❌ Failed downloading matrix data for {target_name}: {e}")
                manifest_rows.append({"tic_id": tic_id, "label": label, "status": "failed"})
                continue
                
        # --- STEP D PROCESSING (RUNS UNIFORMLY FOR LOCAL AND CLOUD RETRIEVALS) ---
        try:
            print(f"⚙️ Running BLS Transit Search & Dual-View binning on data matrices...")
            feats = process_one(tic_id, time, flux)
            
            feats["tic_id"] = tic_id
            feats["label"] = label
            rows.append(feats)
            
            manifest_rows.append({"tic_id": tic_id, "label": label, "status": "ok"})
            print(f"✅ Success -> Period: {feats['bls_period']:.3f} days | SNR: {feats['bls_depth_snr']:.2f}")
            
        except Exception as e:
            print(f"❌ Algorithmic runtime error processing {target_name}: {e}")
            manifest_rows.append({"tic_id": tic_id, "label": label, "status": "failed"})

    # Save out the structural records required by train.py
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(os.path.join(DATA_DIR, "clean_manifest.csv"), index=False)
    
    result_df = pd.DataFrame(rows)
    result_df.to_csv(BLS_FEATURES_PATH, index=False)
    
    print("\n=======================================================")
    print(f"🎉 Pipeline Preparation Complete!")
    print(f"Saved tabular features matrix: {BLS_FEATURES_PATH} ({len(rows)} objects)")
    print(f"Saved processing manifest file: {os.path.join(DATA_DIR, 'clean_manifest.csv')}")
    print("=======================================================")

if __name__ == "__main__":
    fetch_and_build_pipeline()