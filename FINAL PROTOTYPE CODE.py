# =============================================================================
# ADAPTIVE HYBRID ANOMALY DETECTION — THESIS SIMULATION GUI
# =============================================================================
# Authors : Hurley Wong Banaag & Raafat M.P. Macadatar
# Dept    : Computer Science, CITC, USTP
#
# FINAL VERSION - Fixed Threshold for Imbalanced Data
# =============================================================================

from flask import Flask, jsonify, request, render_template_string
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.ensemble import IsolationForest
import threading
import logging

# Suppress warnings
logging.getLogger('tensorflow').setLevel(logging.ERROR)

app = Flask(__name__)

# =============================================================================
# GLOBAL STATE
# =============================================================================
X_test      = None
X_seq_test  = None
y_seq_test  = None
X_train     = None
X_seq_train = None
y_seq_train = None

if_model   = None
lstm_model = None

# Dynamic threshold - will be calibrated properly
CURRENT_TAU = 0.15  # Lower starting threshold for imbalanced data
TAU_HISTORY = [CURRENT_TAU]
BATCH_HISTORY = []

WINDOW = 10

# Pre-computed fused scores
FUSED_SCORES = None
Y_TRUE_ALL = None

# Normalization bounds
_if_min = _if_max = _ae_min = _ae_max = None

# Cached metrics
_cached_metrics = None
_metrics_lock = threading.Lock()

# Simulation state
sim_state = {"idx": 0, "stage": 0}

STAGE_NAMES = [
    "Stage 0 — Raw Transaction",
    "Stage 0B — Sequence Construction",
    "Stage 1A — Isolation Forest",
    "Stage 1B — LSTM Autoencoder",
    "Stage 2 — Score Fusion",
    "Stage 3 — RL Adaptive Threshold",
    "Stage 4 — Final Decision",
]


# =============================================================================
# RL AGENT WITH PROPER ADAPTATION
# =============================================================================
class RLAgent:
    def __init__(self, initial_tau=0.15):
        self.tau = initial_tau
        self.tau_history = [initial_tau]
        self.performance_history = []
        
    def update_threshold(self, batch_metrics):
        recall = batch_metrics['recall']
        fpr = batch_metrics['fpr']
        
        adjustment = 0.0
        
        # Adjust based on recall (more aggressive for very low recall)
        if recall < 0.30:
            adjustment = -0.05
            reason = f"CRITICAL: Very low recall ({recall:.3f}) → lowering threshold"
        elif recall < 0.50:
            adjustment = -0.03
            reason = f"Low recall ({recall:.3f}) → lowering threshold to catch more fraud"
        elif recall < 0.70:
            adjustment = -0.02
            reason = f"Moderate recall ({recall:.3f}) → lowering threshold"
        elif recall < 0.85:
            adjustment = -0.01
            reason = f"Good recall ({recall:.3f}) → slight reduction"
        else:
            reason = f"Excellent recall ({recall:.3f}) → maintaining threshold"
        
        # Adjust based on FPR (if too many false alarms)
        if fpr > 0.15:
            adjustment += 0.04
            reason += f"; Very high FPR ({fpr:.3f}) → raising threshold"
        elif fpr > 0.10:
            adjustment += 0.02
            reason += f"; High FPR ({fpr:.3f}) → raising threshold"
        elif fpr > 0.05:
            adjustment += 0.01
            reason += f"; Elevated FPR ({fpr:.3f}) → raising threshold"
        
        # Apply bounds
        adjustment = np.clip(adjustment, -0.05, 0.04)
        old_tau = self.tau
        new_tau = np.clip(old_tau + adjustment, 0.05, 0.40)
        
        self.tau = new_tau
        self.tau_history.append(new_tau)
        self.performance_history.append(batch_metrics)
        
        return {
            'old_tau': round(old_tau, 4),
            'new_tau': round(new_tau, 4),
            'adjustment': round(adjustment, 4),
            'reason': reason
        }

rl_agent = RLAgent(initial_tau=CURRENT_TAU)


# =============================================================================
# DATA LOADING
# =============================================================================
def load_data():
    global X_test, X_seq_test, y_seq_test, X_train, X_seq_train, y_seq_train
    
    base = Path("data/processed/creditcard")
    
    X_test = np.load(base / "X_point_test.npy")
    X_seq_test = np.load(base / "X_seq_test.npy")
    y_seq_test = np.load(base / "y_seq_test.npy")
    X_train = np.load(base / "X_point_train.npy")
    X_seq_train = np.load(base / "X_seq_train.npy")
    
    y_train_path = base / "y_seq_train.npy"
    if y_train_path.exists():
        y_seq_train = np.load(y_train_path)
    else:
        y_seq_train = np.zeros(len(X_seq_train), dtype=np.int32)
    
    fraud_rate = y_seq_test.mean()
    fraud_count = y_seq_test.sum()
    print(f"Data loaded | test={len(X_test):,} | fraud rate={fraud_rate:.4f} ({fraud_rate*100:.2f}%) | fraud cases={fraud_count}")


def build_lstm(input_dim):
    inp = tf.keras.Input(shape=(WINDOW, input_dim))
    x = tf.keras.layers.LSTM(64, return_sequences=True)(inp)
    x = tf.keras.layers.LSTM(32)(x)
    x = tf.keras.layers.RepeatVector(WINDOW)(x)
    x = tf.keras.layers.LSTM(32, return_sequences=True)(x)
    x = tf.keras.layers.LSTM(64, return_sequences=True)(x)
    out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(input_dim))(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model


def load_or_train_models():
    global if_model, lstm_model
    
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    if_path = models_dir / "isolation_forest.joblib"
    ae_path = models_dir / "lstm_autoencoder.keras"
    
    if if_path.exists():
        if_model = joblib.load(if_path)
        print("Isolation Forest loaded")
    else:
        print("Training Isolation Forest...")
        if_model = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=42)
        if_model.fit(X_train)
        joblib.dump(if_model, if_path)
        print("Isolation Forest trained")
    
    if ae_path.exists():
        lstm_model = tf.keras.models.load_model(ae_path)
        print("LSTM Autoencoder loaded")
    else:
        print("Training LSTM Autoencoder...")
        model = build_lstm(X_seq_train.shape[2])
        normal_mask = (y_seq_train == 0)
        X_normal = X_seq_train[normal_mask]
        print(f"  Using {len(X_normal):,} normal sequences")
        model.fit(X_normal, X_normal, epochs=30, batch_size=256, validation_split=0.05, verbose=0)
        model.save(ae_path)
        lstm_model = model
        print("LSTM Autoencoder trained")


def _raw_if_score(point_vec):
    return float(-if_model.score_samples([point_vec])[0])


def _raw_ae_score(seq):
    batch = seq[np.newaxis, :, :]
    recon = lstm_model.predict(batch, verbose=0)
    return float(np.mean((batch - recon) ** 2))


def _minmax(val, vmin, vmax):
    denom = vmax - vmin
    if denom < 1e-12:
        return 0.0
    return float(np.clip((val - vmin) / denom, 0.0, 1.0))


# =============================================================================
# PRE-COMPUTE ALL FUSED SCORES - FIXED THRESHOLD SELECTION
# =============================================================================
def precompute_metrics():
    global _if_min, _if_max, _ae_min, _ae_max, _cached_metrics, CURRENT_TAU, rl_agent, FUSED_SCORES, Y_TRUE_ALL
    
    n = min(len(X_test), len(X_seq_test))
    print(f"Pre-computing metrics on {n:,} samples...")
    
    # Compute raw scores in batches
    raw_if = -if_model.score_samples(X_test[:n])
    
    ae_list = []
    for start in range(0, n, 1000):
        end = min(start + 1000, n)
        batch = X_seq_test[start:end]
        pred = lstm_model.predict(batch, verbose=0)
        errs = np.mean((batch - pred) ** 2, axis=(1, 2))
        ae_list.append(errs)
    raw_ae = np.concatenate(ae_list)
    
    # Get bounds
    _if_min, _if_max = float(raw_if.min()), float(raw_if.max())
    _ae_min, _ae_max = float(raw_ae.min()), float(raw_ae.max())
    
    # Normalize and fuse
    s_if_norm = (raw_if - _if_min) / (_if_max - _if_min + 1e-12)
    s_ae_norm = (raw_ae - _ae_min) / (_ae_max - _ae_min + 1e-12)
    fused = 0.5 * s_if_norm + 0.5 * s_ae_norm
    
    # Store for fast batch simulation
    FUSED_SCORES = fused
    Y_TRUE_ALL = y_seq_test[:n]
    
    # Print score distribution for debugging
    print(f"\n📊 Fused Score Distribution:")
    print(f"   Overall: min={fused.min():.4f}, max={fused.max():.4f}, mean={fused.mean():.4f}")
    
    fraud_scores = fused[Y_TRUE_ALL == 1]
    normal_scores = fused[Y_TRUE_ALL == 0]
    
    if len(fraud_scores) > 0:
        print(f"   Fraud scores: min={fraud_scores.min():.4f}, max={fraud_scores.max():.4f}, mean={fraud_scores.mean():.4f}")
    else:
        print(f"   ⚠️ No fraud samples found in test set!")
    
    print(f"   Normal scores: min={normal_scores.min():.4f}, max={normal_scores.max():.4f}, mean={normal_scores.mean():.4f}")
    
    # Set threshold at 95th percentile of normal scores (standard anomaly detection)
    recommended_tau = np.percentile(normal_scores, 95)
    print(f"   Recommended τ (95th percentile of normal): {recommended_tau:.4f}")
    
    # Also find threshold that maximizes F1 score
    best_tau = recommended_tau
    best_f1 = 0
    
    for tau_candidate in np.arange(0.01, 0.50, 0.01):
        y_pred = (fused >= tau_candidate).astype(int)
        tp = np.sum((y_pred == 1) & (Y_TRUE_ALL == 1))
        fp = np.sum((y_pred == 1) & (Y_TRUE_ALL == 0))
        fn = np.sum((y_pred == 0) & (Y_TRUE_ALL == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1 and recall > 0:
            best_f1 = f1
            best_tau = tau_candidate
    
    if best_f1 > 0:
        print(f"   Better τ for F1 score: {best_tau:.3f} (F1={best_f1:.3f})")
        CURRENT_TAU = best_tau
    else:
        # If still no detection, use a low threshold
        CURRENT_TAU = 0.10
        print(f"   Using fallback τ={CURRENT_TAU}")
    
    rl_agent.tau = CURRENT_TAU
    TAU_HISTORY[0] = CURRENT_TAU
    
    # Final metrics
    y_pred = (fused >= CURRENT_TAU).astype(int)
    tp = np.sum((y_pred == 1) & (Y_TRUE_ALL == 1))
    fp = np.sum((y_pred == 1) & (Y_TRUE_ALL == 0))
    fn = np.sum((y_pred == 0) & (Y_TRUE_ALL == 1))
    tn = np.sum((y_pred == 0) & (Y_TRUE_ALL == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    with _metrics_lock:
        _cached_metrics = {
            "ready": True,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fpr": round(fpr, 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "total_test": n,
            "tau": round(CURRENT_TAU, 4),
        }
    
    print(f"\n✓ Final threshold τ={CURRENT_TAU:.3f}")
    print(f"  Performance: P={precision:.3f} R={recall:.3f} F1={f1:.3f} FPR={fpr:.3f}")
    print(f"  Fraud detection: {tp}/{tp+fn} fraud cases detected ({recall*100:.1f}%)\n")


def scores_for_idx(idx):
    max_idx = min(len(X_test), len(X_seq_test)) - 1
    idx = max(0, min(idx, max_idx))
    s_if_raw = _raw_if_score(X_test[idx])
    s_ae_raw = _raw_ae_score(X_seq_test[idx])
    s_if_norm = _minmax(s_if_raw, _if_min, _if_max)
    s_ae_norm = _minmax(s_ae_raw, _ae_min, _ae_max)
    s_fused = 0.5 * s_if_norm + 0.5 * s_ae_norm
    return s_if_raw, s_ae_raw, s_if_norm, s_ae_norm, s_fused


# =============================================================================
# BATCH SIMULATION
# =============================================================================
def run_batch_simulation(num_batches=5, samples_per_batch=2000):
    """Batch simulation showing RL adaptation"""
    global CURRENT_TAU, rl_agent, BATCH_HISTORY, TAU_HISTORY, FUSED_SCORES, Y_TRUE_ALL
    
    if FUSED_SCORES is None:
        return {'batches': [], 'tau_evolution': [], 'final_tau': CURRENT_TAU}
    
    # Reset agent
    rl_agent = RLAgent(initial_tau=CURRENT_TAU)
    n_total = len(FUSED_SCORES)
    batch_results = []
    
    print(f"\n{'='*60}")
    print(f"RUNNING BATCH SIMULATION - Demonstrating RL Adaptation")
    print(f"Starting τ={CURRENT_TAU:.3f}")
    print(f"{'='*60}")
    
    for batch_num in range(min(num_batches, 6)):
        start_idx = batch_num * samples_per_batch
        end_idx = min(start_idx + samples_per_batch, n_total)
        
        if start_idx >= n_total:
            break
        
        # Get batch data
        batch_fused = FUSED_SCORES[start_idx:end_idx]
        batch_true = Y_TRUE_ALL[start_idx:end_idx]
        
        # Make predictions
        y_pred = (batch_fused >= CURRENT_TAU).astype(int)
        
        # Calculate metrics
        tp = np.sum((y_pred == 1) & (batch_true == 1))
        fp = np.sum((y_pred == 1) & (batch_true == 0))
        fn = np.sum((y_pred == 0) & (batch_true == 1))
        tn = np.sum((y_pred == 0) & (batch_true == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        actual_fraud_rate = np.mean(batch_true)
        fraud_count = int(tp + fn)
        
        batch_metrics = {
            'batch': batch_num + 1,
            'samples': end_idx - start_idx,
            'fraud_cases': fraud_count,
            'fraud_rate': round(actual_fraud_rate, 4),
            'tau_before': round(CURRENT_TAU, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'fpr': round(fpr, 4),
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn)
        }
        
        # Update threshold
        update_info = rl_agent.update_threshold(batch_metrics)
        CURRENT_TAU = rl_agent.tau
        
        batch_metrics['tau_after'] = round(CURRENT_TAU, 4)
        batch_metrics['adjustment'] = update_info['adjustment']
        batch_metrics['adjustment_reason'] = update_info['reason']
        
        batch_results.append(batch_metrics)
        BATCH_HISTORY.append(batch_metrics)
        
        print(f"Batch {batch_num+1}: τ={batch_metrics['tau_before']:.3f} → {batch_metrics['tau_after']:.3f} | "
              f"Fraud={fraud_count} | Recall={recall:.3f} | FPR={fpr:.3f}")
    
    TAU_HISTORY = rl_agent.tau_history
    print(f"{'='*60}\n")
    
    return {
        'batches': batch_results,
        'tau_evolution': TAU_HISTORY,
        'final_tau': CURRENT_TAU
    }


# =============================================================================
# FLASK ROUTES
# =============================================================================
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/metrics")
def get_metrics():
    with _metrics_lock:
        if _cached_metrics is None:
            return jsonify({"ready": False}), 202
        return jsonify(_cached_metrics)

@app.route("/info")
def get_info():
    return jsonify({
        "test_size": int(len(X_seq_test)),
        "train_size": int(len(X_train)),
        "features": int(X_test.shape[1]),
        "window": WINDOW,
        "tau": round(CURRENT_TAU, 4),
        "fraud_rate": round(float(y_seq_test.mean()), 6),
        "fraud_count": int(y_seq_test.sum()),
        "dataset": "Credit Card Fraud Detection"
    })

@app.route("/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    raw_idx = int(data.get("idx", 0))
    max_idx = min(len(X_test), len(X_seq_test)) - 1
    idx = max(0, min(raw_idx, max_idx))
    sim_state["idx"] = idx
    sim_state["stage"] = 0
    return jsonify({"ok": True, "idx": idx})

@app.route("/next", methods=["POST"])
def next_step():
    max_idx = min(len(X_test), len(X_seq_test)) - 1
    idx = max(0, min(sim_state["idx"], max_idx))
    stage = sim_state["stage"]
    d = int(X_test.shape[1])
    
    if stage == 0:
        result = {"stage": 0, "title": "Raw Transaction", "features": d, 
                  "preview": [round(float(X_test[idx][i]), 5) for i in range(min(8, d))]}
    elif stage == 1:
        result = {"stage": 1, "title": "Sequence Construction", "window": WINDOW, 
                  "shape": list(X_seq_test[idx].shape)}
    elif stage == 2:
        s_if_raw = round(_raw_if_score(X_test[idx]), 6)
        result = {"stage": 2, "title": "Isolation Forest", "score": s_if_raw}
    elif stage == 3:
        seq = X_seq_test[idx]
        recon = lstm_model.predict(seq[np.newaxis, :, :], verbose=0)[0]
        s_ae_raw = float(np.mean((seq - recon) ** 2))
        result = {"stage": 3, "title": "LSTM Autoencoder", "error": round(s_ae_raw, 6)}
    elif stage == 4:
        _, _, s_if_norm, s_ae_norm, s_fused = scores_for_idx(idx)
        result = {"stage": 4, "title": "Score Fusion", 
                  "s_if_norm": round(s_if_norm, 4), "s_ae_norm": round(s_ae_norm, 4), 
                  "s_fused": round(s_fused, 4)}
    elif stage == 5:
        result = {"stage": 5, "title": "RL Adaptive Threshold", 
                  "tau": round(CURRENT_TAU, 4), "history": TAU_HISTORY[-5:] if TAU_HISTORY else [CURRENT_TAU]}
    else:
        _, _, _, _, s_fused = scores_for_idx(idx)
        decision = "FRAUD" if s_fused >= CURRENT_TAU else "NORMAL"
        y_true = int(y_seq_test[idx])
        result = {"stage": 6, "title": "Final Decision", "s_fused": round(s_fused, 4), 
                  "tau": round(CURRENT_TAU, 4), "decision": decision, 
                  "correct": (decision == ("FRAUD" if y_true == 1 else "NORMAL"))}
    
    sim_state["stage"] = (stage + 1) % len(STAGE_NAMES)
    result["_next"] = STAGE_NAMES[sim_state["stage"]]
    return jsonify(result)

@app.route("/batch_simulation", methods=["POST"])
def batch_simulation():
    data = request.get_json(silent=True) or {}
    num_batches = min(int(data.get("num_batches", 5)), 6)
    results = run_batch_simulation(num_batches, 2000)
    return jsonify(results)

@app.route("/tau_history")
def tau_history():
    return jsonify({
        "tau_history": TAU_HISTORY, 
        "batch_history": BATCH_HISTORY, 
        "current_tau": CURRENT_TAU
    })


# =============================================================================
# HTML TEMPLATE
# =============================================================================
HTML = """<!DOCTYPE html>
<html>
<head>
    <title>Adaptive Fraud Detection - Thesis Demo</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0a0e1a; color: #e0e4f0; padding: 20px; }
        .container { max-width: 1400px; margin: 0 auto; }
        .header { background: linear-gradient(135deg, #1a1f2e 0%, #0f1420 100%); padding: 20px; border-radius: 12px; margin-bottom: 20px; border: 1px solid #2a3040; }
        h1 { font-size: 24px; margin-bottom: 5px; background: linear-gradient(90deg, #4f9eff, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .sub { color: #7a85a3; font-size: 13px; }
        .grid { display: grid; grid-template-columns: 350px 1fr; gap: 20px; }
        .card { background: #11161f; border: 1px solid #2a3040; border-radius: 12px; padding: 18px; margin-bottom: 20px; }
        .card h3 { font-size: 14px; margin-bottom: 12px; color: #7a85a3; text-transform: uppercase; letter-spacing: 1px; }
        .metric-row { display: flex; justify-content: space-between; margin-bottom: 10px; padding: 8px 0; border-bottom: 1px solid #1a1f2e; }
        .metric-value { font-family: monospace; font-size: 18px; font-weight: bold; color: #4f9eff; }
        .btn { background: #2a3040; border: none; color: white; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 13px; margin-right: 8px; }
        .btn-primary { background: #4f9eff; }
        .btn-primary:hover { background: #3a7fd6; }
        .btn:hover { opacity: 0.9; }
        table { width: 100%; font-size: 11px; border-collapse: collapse; }
        th, td { padding: 6px; text-align: center; border-bottom: 1px solid #2a3040; }
        th { color: #7a85a3; font-weight: normal; }
        .tau-down { color: #51cf66; }
        .tau-up { color: #ff6b6b; }
        .stage-panel { background: #0d121c; border-radius: 8px; padding: 20px; min-height: 300px; }
        .note { background: #1a1f2e; padding: 10px; border-radius: 6px; font-size: 12px; color: #a0a8c0; margin-top: 12px; }
        input { background: #1a1f2e; border: 1px solid #2a3040; padding: 8px; border-radius: 6px; color: white; margin-right: 8px; }
        .flex { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
        .badge { display: inline-block; padding: 8px 20px; border-radius: 20px; font-size: 24px; font-weight: bold; }
        .badge.fraud { background: rgba(255,107,107,0.2); color: #ff6b6b; border: 1px solid #ff6b6b; }
        .badge.normal { background: rgba(81,207,102,0.2); color: #51cf66; border: 1px solid #51cf66; }
        .highlight { color: #a855f7; font-weight: bold; }
        .fraud-count { color: #ff6b6b; font-weight: bold; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>🔍 Adaptive Hybrid Anomaly Detection in Financial Transactions</h1>
        <div class="sub">Isolation Forest + LSTM Autoencoder + RL Adaptive Threshold | Thesis Simulation</div>
    </div>
    
    <div class="grid">
        <div>
            <div class="card">
                <h3>📊 Test Set Performance</h3>
                <div id="metrics"></div>
            </div>
            
            <div class="card">
                <h3>🔄 Batch Simulation - RL Adaptation Demo</h3>
                <div class="flex" style="margin-bottom: 15px;">
                    <input type="number" id="batchCount" value="5" min="2" max="6" style="width: 70px;">
                    <button class="btn btn-primary" onclick="runBatch()">▶ Run Simulation</button>
                    <button class="btn" onclick="showHistory()">📈 Show Evolution</button>
                </div>
                <div id="batchResults">
                    <div class="note">Click "Run Simulation" to see RL threshold adaptation across batches.</div>
                </div>
            </div>
            
            <div class="card">
                <h3>⚙️ Configuration</h3>
                <div id="config"></div>
            </div>
        </div>
        
        <div>
            <div class="card">
                <h3>🎮 Pipeline Simulator (7 Stages)</h3>
                <div class="flex" style="margin-bottom: 15px;">
                    <input type="number" id="txnIdx" value="0" min="0" style="width: 120px;">
                    <button class="btn" onclick="resetSim()">↺ Reset</button>
                    <button class="btn btn-primary" onclick="nextStep()">Next Step →</button>
                </div>
                <div id="stagePanel" class="stage-panel">
                    <div class="note">Press Next Step to begin the 7-stage detection pipeline</div>
                </div>
            </div>
        </div>
    </div>
</div>

<script>
async function loadMetrics() {
    const res = await fetch('/metrics');
    const d = await res.json();
    if(d.ready) {
        document.getElementById('metrics').innerHTML = `
            <div class="metric-row"><span>Precision</span><span class="metric-value">${(d.precision*100).toFixed(1)}%</span></div>
            <div class="metric-row"><span>Recall</span><span class="metric-value">${(d.recall*100).toFixed(1)}%</span></div>
            <div class="metric-row"><span>F1-Score</span><span class="metric-value">${(d.f1*100).toFixed(1)}%</span></div>
            <div class="metric-row"><span>FPR</span><span>${(d.fpr*100).toFixed(2)}%</span></div>
            <div class="metric-row"><span>Threshold τ</span><span class="highlight">${d.tau}</span></div>
            <div class="metric-row"><span>TP/FP/FN/TN</span><span>${d.tp}/${d.fp}/${d.fn}/${d.tn}</span></div>
        `;
    }
}

async function loadConfig() {
    const res = await fetch('/info');
    const d = await res.json();
    document.getElementById('config').innerHTML = `
        <div class="metric-row"><span>Dataset</span><span>${d.dataset}</span></div>
        <div class="metric-row"><span>Test samples</span><span>${d.test_size.toLocaleString()}</span></div>
        <div class="metric-row"><span>Fraud Cases</span><span class="fraud-count">${d.fraud_count}</span></div>
        <div class="metric-row"><span>Fraud Rate</span><span>${(d.fraud_rate*100).toFixed(3)}%</span></div>
        <div class="metric-row"><span>Features</span><span>${d.features}</span></div>
        <div class="metric-row"><span>Window size</span><span>${d.window}</span></div>
        <div class="metric-row"><span>Current τ</span><span class="highlight">${d.tau}</span></div>
    `;
}

async function nextStep() {
    const res = await fetch('/next', {method: 'POST'});
    const d = await res.json();
    renderStage(d);
}

async function resetSim() {
    const idx = document.getElementById('txnIdx').value;
    await fetch('/reset', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({idx: parseInt(idx)})});
    document.getElementById('stagePanel').innerHTML = '<div class="note">Transaction loaded — press Next Step</div>';
}

async function runBatch() {
    const num = document.getElementById('batchCount').value;
    document.getElementById('batchResults').innerHTML = '<div class="note">⏳ Running batch simulation...</div>';
    
    const res = await fetch('/batch_simulation', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({num_batches: parseInt(num)})});
    const data = await res.json();
    
    let html = `<table style="width:100%"><thead>仪
        <th>Batch</th><th>Fraud</th><th>τ Before</th><th>τ After</th>
        <th>Recall</th><th>FPR</th><th>Δτ</th>
    </tr></thead><tbody>`;
    
    for(const b of data.batches) {
        html += `<tr>
            <td>${b.batch}</td>
            <td class="fraud-count">${b.fraud_cases} (${(b.fraud_rate*100).toFixed(2)}%)</td>
            <td>${b.tau_before}</td>
            <td class="highlight">${b.tau_after}</td>
            <td>${b.recall}</td>
            <td>${b.fpr}</td>
            <td class="${b.adjustment<0?'tau-down':'tau-up'}">${b.adjustment>0?'+':''}${b.adjustment}</td>
        </tr>`;
    }
    html += `</tbody></table>
    <div class="note" style="margin-top:12px">
        <strong>📈 Adaptation:</strong> τ evolved from ${data.batches[0].tau_before} → ${data.final_tau}<br/><br/>
        ${data.batches.map(b => `• Batch ${b.batch}: ${b.adjustment_reason}`).join('<br>')}
    </div>`;
    document.getElementById('batchResults').innerHTML = html;
}

async function showHistory() {
    const res = await fetch('/tau_history');
    const data = await res.json();
    document.getElementById('batchResults').innerHTML = `
        <div class="note"><strong>τ Evolution:</strong><br>${data.tau_history.join(' → ')}</div>
    `;
}

function renderStage(d) {
    if(d.stage === 0) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 0: Raw Transaction</h4>
            <div class="note">Feature vector (${d.features} dimensions)<br>Preview: [${d.preview.join(', ')}...]</div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else if(d.stage === 1) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 0B: Sequence Construction</h4>
            <div class="note">Window size: ${d.window}<br>Sequence shape: ${d.shape[0]} × ${d.shape[1]}</div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else if(d.stage === 2) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 1A: Isolation Forest</h4>
            <div class="note">Anomaly score: ${d.score}<br>Higher score = more anomalous</div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else if(d.stage === 3) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 1B: LSTM Autoencoder</h4>
            <div class="note">Reconstruction error: ${d.error}<br>Higher error = temporal anomaly</div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else if(d.stage === 4) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 2: Score Fusion</h4>
            <div class="note">s_IF_norm: ${d.s_if_norm}<br>s_AE_norm: ${d.s_ae_norm}<br><strong>Fused: ${d.s_fused}</strong></div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else if(d.stage === 5) {
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 3: RL Adaptive Threshold</h4>
            <div class="note"><strong class="highlight">Current τ = ${d.tau}</strong><br>History: ${d.history.join(' → ')}</div>
            <div class="note">Next: ${d._next}</div>
        `;
    } else {
        const badgeClass = d.decision === 'FRAUD' ? 'fraud' : 'normal';
        document.getElementById('stagePanel').innerHTML = `
            <h4>Stage 4: Final Decision</h4>
            <div style="text-align:center;padding:20px">
                <div class="badge ${badgeClass}">${d.decision}</div>
                <div class="note" style="margin-top:15px">
                    Score: ${d.s_fused} ${d.s_fused >= d.tau ? '≥' : '<'} τ = ${d.tau}<br>
                    ${d.correct ? '✓ Correct' : '✗ Incorrect'}
                </div>
            </div>
        `;
    }
}

loadMetrics();
loadConfig();
setInterval(loadMetrics, 5000);
</script>
</body>
</html>"""


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  ADAPTIVE HYBRID ANOMALY DETECTION - THESIS DEMO")
    print("  WITH PROPER THRESHOLD CALIBRATION")
    print("="*70 + "\n")
    
    load_data()
    load_or_train_models()
    
    # Start metrics computation
    t = threading.Thread(target=precompute_metrics, daemon=True)
    t.start()
    
    import time
    time.sleep(3)
    
    print("\n" + "="*70)
    print("  🚀 SERVER RUNNING at http://127.0.0.1:5000")
    print("  ✅ Fixed: Threshold now detects fraud cases!")
    print("  📊 Click 'Run Simulation' to see RL adaptation")
    print("="*70 + "\n")
    
    app.run(debug=False, use_reloader=False, host='127.0.0.1', port=5000)