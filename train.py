import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Project directory paths
DATA_DIR = "data"
FEATURE_DIR = "features"
BLS_FEATURES_PATH = os.path.join(DATA_DIR, "bls_features.csv")

# ---------------------------------------------------------
# 1. OPTIMIZED MEMORY LOADING FOR 8GB RAM
# ---------------------------------------------------------
def load_dataset():
    if not os.path.exists(BLS_FEATURES_PATH):
        raise FileNotFoundError(
            f"Missing tabular features! Please run 'python download_and_process.py' first."
        )
        
    df = pd.read_csv(BLS_FEATURES_PATH)
    tic_ids = df['tic_id'].values.astype(int)
    y_labels = df['label'].values.astype(int)
    
    # Cast tabular statistics directly to float32 to save RAM headroom
    stat_features = df.drop(columns=['tic_id', 'label']).values.astype(np.float32)
    
    global_views = []
    local_views = []
    
    print("⏳ Vectorizing dual-view tensor arrays into memory allocations...")
    for tic_id in tic_ids:
        g_path = os.path.join(FEATURE_DIR, f"{tic_id}_global.npy")
        l_path = os.path.join(FEATURE_DIR, f"{tic_id}_local.npy")
        
        # Explicit float32 casting reduces data memory usage by 50%
        global_views.append(np.load(g_path).astype(np.float32).reshape(2001, 1))
        local_views.append(np.load(l_path).astype(np.float32).reshape(201, 1))
        
    return np.array(global_views), np.array(local_views), stat_features, y_labels

# ---------------------------------------------------------
# 2. SEVERE CLASS IMBALANCE FOCAL LOSS 
# ---------------------------------------------------------
def focal_loss(gamma=2.0, alpha=0.25):
    """Down-weights easy background examples to prioritize sparse planet signals."""
    def focal_loss_fixed(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = alpha * y_true * tf.math.pow((1.0 - y_pred), gamma) + \
                 (1.0 - alpha) * (1.0 - y_true) * tf.math.pow(y_pred, gamma)
        return tf.reduce_mean(weight * cross_entropy)
    return focal_loss_fixed

# ---------------------------------------------------------
# 3. DUAL-BRANCH 1D CNN ARCHITECTURE
# ---------------------------------------------------------
def build_dual_view_cnn(global_shape=(2001, 1), local_shape=(201, 1)):
    """Extracts joint latent embeddings across multi-scale light curve perspectives."""
    # Branch A: Global View (Full Orbital Context)
    global_input = layers.Input(shape=global_shape, name='global_input')
    x1 = layers.Conv1D(32, kernel_size=5, activation='relu', padding='same')(global_input)
    x1 = layers.MaxPool1D(pool_size=2)(x1)
    x1 = layers.Conv1D(64, kernel_size=5, activation='relu', padding='same')(x1)
    x1 = layers.MaxPool1D(pool_size=2)(x1)
    x1 = layers.Flatten()(x1)
    
    # Branch B: Local View (Zoomed Centroid / Transit Core)
    local_input = layers.Input(shape=local_shape, name='local_input')
    x2 = layers.Conv1D(16, kernel_size=3, activation='relu', padding='same')(local_input)
    x2 = layers.MaxPool1D(pool_size=2)(x2)
    x2 = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(x2)
    x2 = layers.MaxPool1D(pool_size=2)(x2)
    x2 = layers.Flatten()(x2)
    
    # Feature Fusion Bridge
    merged = layers.concatenate([x1, x2], name='deep_features_layer')
    dense1 = layers.Dense(64, activation='relu')(merged)
    output = layers.Dense(1, activation='sigmoid', name='cnn_output')(dense1)
    
    model = models.Model(inputs=[global_input, local_input], outputs=output)
    return model

# ---------------------------------------------------------
# 4. ROBUST EXECUTION CORE ENGINE
# ---------------------------------------------------------
if __name__ == "__main__":
    print("🛰️ Initializing ISRO Exoplanet Training Pipeline Engine...")
    
    # GPU Verification Check for your RTX 3050 Ti
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"🚀 CUDA Hardware Acceleration Engaged: {gpus[0].name}")
    else:
        print("💻 Running on CPU. (Ensure CUDA/cuDNN toolkit is configured for local GPU use)")

    try:
        X_g, X_l, X_s, y = load_dataset()
        print(f"📊 Dataset Loaded Successfully. Size: {len(y)} target matrices.")
    except FileNotFoundError as error_msg:
        print(f"\n❌ Pipeline Execution Terminated: {error_msg}")
        exit()

    # Dynamic fallback check: If catalog size is too small to split, avoid mathematically invalid train splits.
    if len(y) < 10:
        print("⚠️ Warning: Minimal target catalog detected. Skipping validation split to prevent math failure.")
        X_train_g, X_test_g = X_g, X_g
        X_train_l, X_test_l = X_l, X_l
        X_train_s, X_test_s = X_s, X_s
        y_train, y_test = y, y
    else:
        # Standard robust stratified 80-20 partition split
        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y)
        
        X_train_g, X_test_g = X_g[train_idx], X_g[test_idx]
        X_train_l, X_test_l = X_l[train_idx], X_l[test_idx]
        X_train_s, X_test_s = X_s[train_idx], X_s[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

    # Calculate dynamic positive weight scaling ratio to fight astronomical class imbalance
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    imbalance_ratio = neg_count / pos_count if pos_count > 0 else 1.0

    # Initialize and fit Neural Layer Network
    cnn_model = build_dual_view_cnn()
    cnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=focal_loss(gamma=2.0, alpha=0.25),
        metrics=['accuracy']
    )
    
    print("\n⏳ Executing Phase 1 Training: Dual-Branch 1D CNN + Focal Loss...")
    cnn_model.fit([X_train_g, X_train_l], y_train, epochs=15, batch_size=16, verbose=1)
    
    # Export full network configurations
    cnn_model.save("exoplanet_cnn_model.keras")
    print("💾 Saved CNN Model to disk as 'exoplanet_cnn_model.keras'")
    
    # Build Deep Latent Embeddings Extractor Layer
    feature_extractor = models.Model(inputs=cnn_model.input, 
                                     outputs=cnn_model.get_layer('deep_features_layer').output)
    
    deep_train = feature_extractor.predict([X_train_g, X_train_l], verbose=0)
    deep_test = feature_extractor.predict([X_test_g, X_test_l], verbose=0)
    
    # Merge extracted latent vectors directly into the Step D 25 hand-crafted statistical parameters
    xgb_train_matrix = np.hstack([deep_train, X_train_s])
    xgb_test_matrix = np.hstack([deep_test, X_test_s])
    
    print("\n⏳ Executing Phase 2 Training: Optimizing Gradient-Boosted Tree Ensemble...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.04,
        scale_pos_weight=imbalance_ratio,
        eval_metric='logloss'
    )
    xgb_model.fit(xgb_train_matrix, y_train)
    
    # Export booster tree ensemble configuration
    with open("exoplanet_xgb_ensemble.pkl", "wb") as file_out:
        pickle.dump(xgb_model, file_out)
    print("💾 Saved XGBoost Ensemble to disk as 'exoplanet_xgb_ensemble.pkl'")
    
    # Cache background slice parameters specifically for Streamlit SHAP generation requirements
    np.save("shap_background.npy", xgb_train_matrix[:min(20, len(xgb_train_matrix))])
    print("💾 Saved SHAP background distribution dataset array.")
    
    # ---------------------------------------------------------
    # 5. INTEGRATED METRIC VALIDATION & PERFORMANCE PRINTOUT
    # ---------------------------------------------------------
    print("\n=======================================================")
    print("🎯 FINAL SYSTEM EVALUATION METRICS")
    print("=======================================================")
    
    y_preds = xgb_model.predict(xgb_test_matrix)
    acc = accuracy_score(y_test, y_preds)
    print(f"📊 Global System Accuracy Score: {acc * 100:.2f}%\n")
    
    print("📋 Classification Precision & Recall Matrix Breakdown:")
    print(classification_report(y_test, y_preds, target_names=["Noise/EB", "Exoplanet"]))
    
    print("🧩 Formatted System Confusion Matrix Output:")
    cm = confusion_matrix(y_test, y_preds)
    
    print(f"                      Predicted Noise     Predicted Planet")
    print(f"Actual Noise/EB (0):       {cm[0][0]:<10}          {cm[0][1]:<10}")
    
    if len(cm) > 1:
        print(f"Actual Planet   (1):       {cm[1][0]:<10}          {cm[1][1]:<10}")
    else:
        print(f"Actual Planet   (1):       0               0")
    print("=======================================================")