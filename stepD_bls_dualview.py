"""
STEP D: BLS transit search + dual-view construction
"""
import os
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

DATA_DIR = "data"
CLEAN_DIR = "lightcurves_clean"
FEATURE_DIR = "features"
os.makedirs(FEATURE_DIR, exist_ok=True)

CLEAN_MANIFEST_PATH = os.path.join(DATA_DIR, "clean_manifest.csv")
BLS_FEATURES_PATH = os.path.join(DATA_DIR, "bls_features.csv")

GLOBAL_BINS = 2001
LOCAL_BINS = 201
LOCAL_WINDOW_DURATIONS = 4  

def run_bls(time: np.ndarray, flux: np.ndarray):
    baseline = float(time.max() - time.min())
    min_period = 0.5
    max_period = max(min_period * 2, baseline / 2.0)
    max_duration = min_period * 0.3
    durations = np.linspace(0.02, max_duration, 10)
    model = BoxLeastSquares(time, flux)
    periodogram = model.autopower(durations, minimum_period=min_period, maximum_period=max_period)
    best_idx = int(np.argmax(periodogram.power))
    best_period = float(periodogram.period[best_idx])
    best_duration = float(periodogram.duration[best_idx])
    best_t0 = float(periodogram.transit_time[best_idx])
    best_power = float(periodogram.power[best_idx])
    stats = model.compute_stats(best_period, best_duration, best_t0)
    depth_val, depth_err = float(stats["depth"][0]), float(stats["depth"][1])
    depth_snr = depth_val / depth_err if depth_err > 0 else 0.0
    return {
        "period": best_period, "duration": best_duration, "t0": best_t0, "power": best_power,
        "depth": depth_val, "depth_err": depth_err, "depth_snr": depth_snr,
        "depth_odd": float(stats["depth_odd"][0]), "depth_even": float(stats["depth_even"][0]),
    }

def phase_fold(time, flux, period, t0):
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    order = np.argsort(phase)
    return phase[order], flux[order]

def bin_view(phase, flux, n_bins, phase_min, phase_max):
    edges = np.linspace(phase_min, phase_max, n_bins + 1)
    fill = np.median(flux)
    binned = np.full(n_bins, fill)
    bin_idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() > 0:
            binned[b] = np.median(flux[mask])
    return binned

def _skew(x):
    m, s = np.mean(x), np.std(x)
    return float(np.mean(((x - m) / s) ** 3)) if s > 0 else 0.0

def _kurtosis(x):
    m, s = np.mean(x), np.std(x)
    return float(np.mean(((x - m) / s) ** 4) - 3.0) if s > 0 else 0.0

def extract_25_features(time, flux, bls_result, global_view, local_view):
    period, duration, t0, depth = bls_result["period"], bls_result["duration"], bls_result["t0"], bls_result["depth"]
    feats = {}
    feats["bls_period"] = period
    feats["bls_duration"] = duration
    feats["bls_depth"] = depth
    feats["bls_power"] = bls_result["power"]
    feats["bls_depth_snr"] = bls_result["depth_snr"]
    feats["global_mean"] = float(np.mean(global_view))
    feats["global_std"] = float(np.std(global_view))
    feats["global_min"] = float(np.min(global_view))
    feats["global_max"] = float(np.max(global_view))
    feats["global_median"] = float(np.median(global_view))
    feats["global_skew"] = _skew(global_view)
    feats["global_kurtosis"] = _kurtosis(global_view)
    feats["global_range"] = feats["global_max"] - feats["global_min"]
    feats["local_mean"] = float(np.mean(local_view))
    feats["local_std"] = float(np.std(local_view))
    feats["local_min"] = float(np.min(local_view))
    feats["local_max"] = float(np.max(local_view))
    feats["local_median"] = float(np.median(local_view))
    feats["local_skew"] = _skew(local_view)
    feats["local_kurtosis"] = _kurtosis(local_view)
    feats["local_depth_vs_global_std"] = ((1.0 - feats["local_min"]) / feats["global_std"] if feats["global_std"] > 0 else 0.0)
    feats["odd_transit_depth"] = bls_result["depth_odd"]
    feats["even_transit_depth"] = bls_result["depth_even"]
    sec_phase, sec_flux = phase_fold(time, flux, period, t0 + period / 2)
    in_secondary = np.abs(sec_phase) < (duration / period)
    feats["secondary_depth"] = float(1.0 - np.median(sec_flux[in_secondary])) if in_secondary.sum() > 0 else 0.0
    feats["secondary_to_primary_ratio"] = feats["secondary_depth"] / depth if depth > 0 else 0.0
    return feats

def process_one(tic_id, time, flux):
    bls_result = run_bls(time, flux)
    period, duration, t0 = bls_result["period"], bls_result["duration"], bls_result["t0"]
    phase, flux_folded = phase_fold(time, flux, period, t0)
    global_view = bin_view(phase, flux_folded, GLOBAL_BINS, -0.5, 0.5)
    local_half_width = min((LOCAL_WINDOW_DURATIONS * duration) / period / 2, 0.45)
    local_view = bin_view(phase, flux_folded, LOCAL_BINS, -local_half_width, local_half_width)
    features = extract_25_features(time, flux, bls_result, global_view, local_view)
    np.save(os.path.join(FEATURE_DIR, f"{tic_id}_global.npy"), global_view)
    np.save(os.path.join(FEATURE_DIR, f"{tic_id}_local.npy"), local_view)
    return features

def main():
    manifest = pd.read_csv(CLEAN_MANIFEST_PATH)
    ok_targets = manifest[manifest["status"] == "ok"]
    rows = []
    for i, row in ok_targets.iterrows():
        tic_id, label = int(row["tic_id"]), int(row["label"])
        clean_path = os.path.join(CLEAN_DIR, f"{tic_id}.csv")
        df = pd.read_csv(clean_path)
        time, flux = df["time"].values, df["flux"].values
        try:
            feats = process_one(tic_id, time, flux)
            feats["tic_id"], feats["label"] = tic_id, label
            rows.append(feats)
        except Exception as e:
            pass
    result_df = pd.DataFrame(rows)
    result_df.to_csv(BLS_FEATURES_PATH, index=False)

if __name__ == "__main__":
    main()
