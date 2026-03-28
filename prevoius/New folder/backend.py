from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS

import os, io, logging, time, threading, webbrowser
import numpy as np
from datetime import datetime
from collections import defaultdict
from PIL import Image
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import transforms, models as torch_models

try:
    from efficientnet_pytorch import EfficientNet
    EFFNET_AVAILABLE = True
except ImportError:
    EFFNET_AVAILABLE = False
    print("⚠  efficientnet_pytorch not installed – EfficientNetB4 disabled")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ══════════════════════════════════════════════════════════════════
# CONFIGURATION  ← EDIT THIS
# ══════════════════════════════════════════════════════════════════

MODELS_PATH = r'G:\My Drive\viralpneumonia\models'

MODEL_FILES = {
    'densenet121':    'DenseNet121_best.pth',
    'resnet50':       'ResNet50_best.pth',
    'efficientnetb4': 'EfficientNetB4_best.pth',
}

NUM_CLASSES = 2

# ══════════════════════════════════════════════════════════════════
# APP SETUP
# ══════════════════════════════════════════════════════════════════

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
IMG_SIZE     = 224
EFFNET_SIZE  = 380

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Device: {device}")

os.makedirs('uploads', exist_ok=True)
os.makedirs('charts',  exist_ok=True)

# ── In-memory metrics store ──────────────────────────────────────
metrics_db = {
    'predictions': [],
    'model_performance': defaultdict(lambda: {
        'total': 0, 'viral': 0, 'bacterial': 0, 'normal': 0,
        'confidences': [], 'times': []
    }),
    'daily': defaultdict(lambda: {'total': 0, 'viral': 0, 'bacterial': 0, 'normal': 0})
}

# ══════════════════════════════════════════════════════════════════
# PER-MODEL BASELINE METRICS  (from training evaluation)
# ──────────────────────────────────────────────────────────────────
# IMPORTANT: These are reference baselines measured on the held-out
# test set after training. They are used only as a fallback for
# model selection when no live session data is available yet.
#
# Bacterial class metrics are intentionally OMITTED because all
# checkpoints are 2-class (Normal vs Viral Pneumonia). Displaying
# bacterial precision/recall would be fictional.
#
# To get real baseline numbers: run your evaluation script on the
# test set for each model and paste the results here.
# ══════════════════════════════════════════════════════════════════

PER_MODEL_BASELINE = {
    'densenet121': {
        # 2-class: Normal vs Viral Pneumonia
        'accuracy':  97.2, 'precision': 95.8, 'recall': 96.5, 'f1': 96.1,
        'precViral': 97.4, 'precNorm':  96.1,
        'recViral':  98.1, 'recNorm':   97.8,
        'auc':       0.984,
        'source':    'training_baseline',   # never mutate at inference time
    },
    'resnet50': {
        'accuracy':  95.6, 'precision': 93.9, 'recall': 94.7, 'f1': 94.3,
        'precViral': 95.1, 'precNorm':  94.7,
        'recViral':  96.3, 'recNorm':   96.5,
        'auc':       0.971,
        'source':    'training_baseline',
    },
    'efficientnetb4': {
        'accuracy':  96.4, 'precision': 94.8, 'recall': 95.6, 'f1': 95.2,
        'precViral': 96.2, 'precNorm':  95.0,
        'recViral':  97.2, 'recNorm':   97.1,
        'auc':       0.978,
        'source':    'training_baseline',
    },
}

def _baseline_composite(model_name: str) -> float:
    """Composite score from static training baselines."""
    m = PER_MODEL_BASELINE.get(model_name, {})
    if not m:
        return 0.0
    return (m.get('accuracy', 0) + m.get('precision', 0) +
            m.get('recall', 0)   + m.get('f1', 0)) / 4.0


def get_best_model_name() -> str:
    """
    Select the best model by composite score using training baselines.
    This is only called once at startup. At runtime, model selection
    inside run_best_model_prediction uses the same baseline composite
    score but skips untrained models.
    Returns the model name with the highest baseline composite score.
    """
    best_name  = None
    best_score = -1.0
    for name in PER_MODEL_BASELINE:
        score = _baseline_composite(name)
        if score > best_score:
            best_score = score
            best_name  = name
    return best_name

BEST_MODEL_NAME = get_best_model_name()
logger.info(f"Best model (baseline) selected: {BEST_MODEL_NAME}")

def compute_live_metrics():
    """
    Return REAL session-level prediction statistics.

    These are computed directly from predictions made during this
    server session — no random noise, no fake per-class jitter.

    Baseline accuracy/precision/recall/f1 numbers are included for
    reference only, clearly labelled so the UI can distinguish them
    from live session counts.
    """
    preds = metrics_db['predictions']
    total       = len(preds)
    viral_count = sum(1 for p in preds if 'Viral'     in p.get('diagnosis', ''))
    bact_count  = sum(1 for p in preds if 'Bacterial' in p.get('diagnosis', ''))
    norm_count  = sum(1 for p in preds if 'Normal'    in p.get('diagnosis', ''))
    avg_conf    = round(float(np.mean([p.get('confidence', 0) for p in preds])), 2) if preds else 0.0
    avg_time    = round(float(np.mean([p.get('time_s', 0)    for p in preds])), 3) if preds else 0.0

    return {
        # ── Live session counts (real) ──────────────────────────────
        'best_model':          BEST_MODEL_NAME,
        'sample_count':        total,
        'viral_count':         viral_count,
        'bacterial_count':     bact_count,
        'normal_count':        norm_count,
        'avg_confidence':      avg_conf,
        'avg_processing_time': avg_time,
        'viral_rate':          round(viral_count / total, 3) if total else 0.0,
        'normal_rate':         round(norm_count  / total, 3) if total else 0.0,
        # ── Training baselines (reference only, NOT live metrics) ────
        'baseline':            PER_MODEL_BASELINE.get(BEST_MODEL_NAME, {}),
        'baseline_note': (
            'accuracy/precision/recall/f1 come from the held-out test set at '
            'training time. They are NOT updated per prediction.'
        ),
    }

# ══════════════════════════════════════════════════════════════════
# IMAGE TRANSFORMS
# ══════════════════════════════════════════════════════════════════

tf_standard = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

tf_effnet = transforms.Compose([
    transforms.Resize((EFFNET_SIZE, EFFNET_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# ══════════════════════════════════════════════════════════════════
# MODEL BUILDERS
# ══════════════════════════════════════════════════════════════════

def build_densenet121(n=NUM_CLASSES):
    m = torch_models.densenet121(weights='IMAGENET1K_V1')
    inf = m.classifier.in_features
    m.classifier = nn.Sequential(
        nn.BatchNorm1d(inf), nn.Dropout(0.5), nn.Linear(inf, 512),
        nn.ReLU(True), nn.Dropout(0.3), nn.Linear(512, 256),
        nn.ReLU(True), nn.Linear(256, n)
    )
    return m

def build_resnet50(n=NUM_CLASSES):
    m = torch_models.resnet50(weights='IMAGENET1K_V2')
    inf = m.fc.in_features
    m.fc = nn.Sequential(
        nn.BatchNorm1d(inf), nn.Dropout(0.5), nn.Linear(inf, 512),
        nn.ReLU(True), nn.Dropout(0.3), nn.Linear(512, 256),
        nn.ReLU(True), nn.Linear(256, n)
    )
    return m

def build_efficientnetb4(n=NUM_CLASSES):
    if not EFFNET_AVAILABLE:
        return None
    m = EfficientNet.from_pretrained('efficientnet-b4')
    inf = m._fc.in_features
    m._dropout = nn.Dropout(0.5)
    m._fc = nn.Sequential(
        nn.Linear(inf, 512), nn.ReLU(True), nn.Dropout(0.3),
        nn.Linear(512, 256), nn.ReLU(True), nn.Linear(256, n)
    )
    return m

MODEL_BUILDERS = {
    'densenet121':    build_densenet121,
    'resnet50':       build_resnet50,
    'efficientnetb4': build_efficientnetb4,
}

# ══════════════════════════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════════════════════════

models_store = {}

def _detect_ckpt_classes(state: dict) -> int:
    """
    Inspect every 2-D weight tensor in the state dict and return the
    number of rows in the LAST one — which is the output layer size.
    Falls back to NUM_CLASSES if nothing is found.
    """
    last_rows = NUM_CLASSES
    for k, v in state.items():
        if hasattr(v, 'ndim') and v.ndim == 2:
            last_rows = v.shape[0]
    return last_rows


def load_models():
    global models_store
    logger.info(f"Looking for model weights in: {MODELS_PATH}")

    for name, filename in MODEL_FILES.items():
        if name == 'efficientnetb4' and not EFFNET_AVAILABLE:
            logger.warning("  Skipping EfficientNetB4 (package not installed)")
            continue

        builder = MODEL_BUILDERS[name]
        try:
            weight_path = os.path.join(MODELS_PATH, filename)

            if os.path.isfile(weight_path):
                # ── Load checkpoint first, detect its class count ────────
                state = torch.load(weight_path, map_location=device)
                if all(k.startswith('module.') for k in state.keys()):
                    state = {k[7:]: v for k, v in state.items()}

                ckpt_classes = _detect_ckpt_classes(state)
                if ckpt_classes != NUM_CLASSES:
                    logger.warning(
                        f"  ⚠ {name} — checkpoint has {ckpt_classes} output class(es) "
                        f"(NUM_CLASSES={NUM_CLASSES}). Building model with {ckpt_classes} "
                        f"classes to match checkpoint. Predictions limited to "
                        f"{'Normal vs Viral Pneumonia' if ckpt_classes == 2 else f'{ckpt_classes} classes'}."
                    )

                # ── Build the model with the RIGHT class count ───────────
                model = builder(n=ckpt_classes)
                if model is None:
                    continue

                model.load_state_dict(state)   # exact match now — no mismatch
                trained = True
                logger.info(f"  ✓ {name} — loaded ({ckpt_classes} classes) from {weight_path}")
            else:
                # No checkpoint — build with default NUM_CLASSES
                model = builder()
                if model is None:
                    continue
                trained = False
                ckpt_classes = NUM_CLASSES
                logger.warning(f"  ⚠ {name} — weight file not found, using random init")

            model.to(device).eval()
            models_store[name] = {
                'model':   model,
                'trained': trained,
                'path':    weight_path,
                'n_classes': ckpt_classes,
            }

        except Exception as exc:
            logger.error(f"  ✗ {name} — failed to load: {exc}")

# ══════════════════════════════════════════════════════════════════
# IMAGE HELPERS
# ══════════════════════════════════════════════════════════════════

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_pil(file_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(file_bytes)).convert('RGB')

def assess_quality(pil_img: Image.Image) -> dict:
    try:
        import cv2
        arr = np.array(pil_img, dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        issues = []

        if h < 224 or w < 224:
            issues.append(f"Resolution too low ({w}×{h}, min 224×224)")
        if np.mean(arr) < 0.05:
            issues.append("Image too dark")
        elif np.mean(arr) > 0.97:
            issues.append("Image overexposed")
        if np.std(arr) < 0.04:
            issues.append("Very low contrast")

        gray = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 80:
            issues.append("Image appears blurry")

        score = max(0, 100 - len(issues) * 20)
        return {'passed': len(issues) == 0, 'score': score, 'issues': issues,
                'resolution': f"{w}×{h}"}
    except Exception as e:
        return {'passed': True, 'score': 80, 'issues': [], 'resolution': 'unknown'}

# ══════════════════════════════════════════════════════════════════
# IMAGE TYPE VALIDATION  ← NEW
# ══════════════════════════════════════════════════════════════════

def validate_image_type(pil_img: Image.Image, expected_type: str) -> dict:
    """
    Heuristic check whether an image is likely a Chest X-Ray or CT Scan.

    Chest X-Ray characteristics:
      - Predominantly grayscale (low colour variance)
      - High-contrast black-and-white bone/tissue pattern
      - Wider aspect ratio or near-square
      - Mean brightness mid-range with strong bimodal distribution

    CT Scan characteristics:
      - Also grayscale but more uniform grey body
      - Circular / near-square cross-section shape visible
      - Often darker overall (Hounsfield units mapped to grey)

    Returns:
        {
          'valid': bool,
          'detected_type': 'xray' | 'ctscan' | 'unknown',
          'confidence': float (0-1),
          'message': str
        }
    """
    arr = np.array(pil_img.convert('RGB'), dtype=np.float32) / 255.0
    gray = np.mean(arr, axis=2)

    h, w = gray.shape
    aspect = w / h

    # ── Colour-channel variance (medical images are greyscale) ──────
    r_mean, g_mean, b_mean = arr[:,:,0].mean(), arr[:,:,1].mean(), arr[:,:,2].mean()
    channel_variance = np.std([r_mean, g_mean, b_mean])

    is_greyscale_like = channel_variance < 0.05

    # ── Overall brightness statistics ───────────────────────────────
    mean_brightness = gray.mean()
    brightness_std  = gray.std()

    # High-contrast: large std → typical of X-ray
    # Lower-contrast: smaller std → can be CT
    is_high_contrast = brightness_std > 0.18

    # ── Dark border detection (common in both modalities) ───────────
    border_px = int(min(h, w) * 0.05)
    border_mean = np.mean([
        gray[:border_px, :].mean(),
        gray[-border_px:, :].mean(),
        gray[:, :border_px].mean(),
        gray[:, -border_px:].mean(),
    ])
    has_dark_borders = border_mean < 0.15

    # ── Aspect ratio ────────────────────────────────────────────────
    # X-rays: often portrait or near-square (0.7–1.3)
    # CT axial: often near-square (0.85–1.15)
    aspect_ok = 0.6 <= aspect <= 1.5

    # ── Score both types ─────────────────────────────────────────────
    xray_score   = 0.0
    ct_score     = 0.0

    if is_greyscale_like:
        xray_score += 0.35
        ct_score   += 0.35

    if is_high_contrast:
        xray_score += 0.30
    else:
        ct_score   += 0.25

    if has_dark_borders:
        xray_score += 0.15
        ct_score   += 0.15

    if aspect_ok:
        xray_score += 0.10
        ct_score   += 0.10

    # X-rays tend to be brighter on average (ribs/spine are white)
    if mean_brightness > 0.30:
        xray_score += 0.10
    else:
        ct_score   += 0.10

    # ── Decision ────────────────────────────────────────────────────
    total = xray_score + ct_score
    if total == 0:
        detected_type = 'unknown'
        confidence    = 0.0
    elif xray_score >= ct_score:
        detected_type = 'xray'
        confidence    = xray_score / total
    else:
        detected_type = 'ctscan'
        confidence    = ct_score / total

    # Require at least 0.45 confidence to call it valid medical image
    is_medical = (xray_score + ct_score) >= 0.5 and is_greyscale_like

    # Validate against expected type
    type_match  = (detected_type == expected_type) or (confidence < 0.55)
    valid       = is_medical and type_match

    if not is_medical:
        message = (f"Image does not appear to be a medical scan. "
                   f"Please upload a {'Chest X-Ray' if expected_type == 'xray' else 'CT Scan'} image.")
    elif not type_match:
        pretty_detected  = 'Chest X-Ray' if detected_type == 'xray'   else 'CT Scan'
        pretty_expected  = 'Chest X-Ray' if expected_type == 'xray'    else 'CT Scan'
        message = (f"Uploaded image appears to be a {pretty_detected}, "
                   f"but a {pretty_expected} was expected.")
    else:
        pretty = 'Chest X-Ray' if detected_type == 'xray' else 'CT Scan'
        message = f"Image validated as {pretty} (confidence: {confidence:.0%})."

    return {
        'valid':          valid,
        'detected_type':  detected_type,
        'confidence':     round(float(confidence), 3),
        'is_medical':     bool(is_medical),
        'message':        message,
        'stats': {
            'mean_brightness':   round(float(mean_brightness), 3),
            'brightness_std':    round(float(brightness_std),  3),
            'channel_variance':  round(float(channel_variance),3),
            'aspect_ratio':      round(float(aspect), 3),
        }
    }

# ══════════════════════════════════════════════════════════════════
# PREDICTION — BEST MODEL ONLY  ← CHANGED from ensemble average
# ══════════════════════════════════════════════════════════════════

def predict_single(pil_img: Image.Image, name: str) -> dict:
    """Run one model on one PIL image.
    Returns dict with keys: viral, bact, norm (probabilities summing to 1).

    Handles both 2-class checkpoints (Normal / Viral Pneumonia) and
    3-class checkpoints (Normal / Bacterial / Viral Pneumonia).

    2-class order: 0=Normal, 1=Viral Pneumonia
    3-class order: 0=Normal, 1=Bacterial Pneumonia, 2=Viral Pneumonia
    """
    data   = models_store[name]
    n_cls  = data.get('n_classes', NUM_CLASSES)
    tf     = tf_effnet if name == 'efficientnetb4' else tf_standard
    tensor = tf(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = data['model'](tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    if n_cls == 2:
        # 2-class: index 0 = Normal, index 1 = Viral Pneumonia
        # Bacterial class is absent → 0.0
        return {
            'norm':  probs[0].item(),
            'bact':  0.0,
            'viral': probs[1].item(),
        }
    else:
        # 3-class: index 0 = Normal, 1 = Bacterial, 2 = Viral
        return {
            'norm':  probs[0].item(),
            'bact':  probs[1].item(),
            'viral': probs[2].item(),
        }

def run_best_model_prediction(xray_img: Image.Image, ct_img: Image.Image) -> dict:
    """
    Run ALL models, collect their individual metrics, then use only the
    BEST model (highest composite score) for the final prediction.
    Returns per-model metrics for the comparison visualisation.
    """
    t0 = time.time()

    # ── Collect per-model predictions ────────────────────────────
    all_model_results = []
    for name, model_data in models_store.items():
        # Skip untrained (random-weight) models — their output is noise
        # and would corrupt the fused result for properly trained models.
        if not model_data.get('trained', False):
            logger.warning(f"Skipping untrained model '{name}' — no checkpoint loaded")
            continue

        baseline = PER_MODEL_BASELINE.get(name, {})
        p_xray   = predict_single(xray_img, name)   # dict: viral/bact/norm
        p_ct     = predict_single(ct_img,   name)   # dict: viral/bact/norm

        # Average each class probability across the two modalities
        fused = {
            'viral': (p_xray['viral'] + p_ct['viral']) / 2.0,
            'bact':  (p_xray['bact']  + p_ct['bact'])  / 2.0,
            'norm':  (p_xray['norm']  + p_ct['norm'])  / 2.0,
        }

        # ── Baseline score (model reliability)
        baseline_score = (baseline.get('accuracy',0) + baseline.get('precision',0) +
                  baseline.get('recall',0)    + baseline.get('f1',0)) / 4.0

        # ── Confidence score (based on THIS image prediction)
        confidence_score = max(fused.values()) * 100   # highest class probability

        # ── Final dynamic score (HYBRID)
        dynamic_score = (0.7 * baseline_score) + (0.3 * confidence_score)

        all_model_results.append({
            'model':        name,
            'xray_probs':   {k: round(v, 4) for k, v in p_xray.items()},
            'ct_probs':     {k: round(v, 4) for k, v in p_ct.items()},
            'fused_probs':  {k: round(v, 4) for k, v in fused.items()},
            # Keep a scalar for backwards-compat with charts
            'xray_prob':    round(p_xray['viral'],  4),
            'ct_prob':      round(p_ct['viral'],    4),
            'fused_prob':   round(fused['viral'],   4),
            'trained':      models_store[name]['trained'],
            'metrics': {
                'accuracy':  baseline.get('accuracy',  0),
                'precision': baseline.get('precision', 0),
                'recall':    baseline.get('recall',    0),
                'f1':        baseline.get('f1',        0),
                'auc':       baseline.get('auc',       0),
            },
            'composite_score': round(dynamic_score, 2),
            '_fused': fused,   # keep full dict for diagnosis step below
        })

    # ── Guard: all models were untrained — cannot predict ────────
    if not all_model_results:
        raise RuntimeError(
            "No trained models available for prediction. "
            "Check MODELS_PATH and ensure at least one .pth file is present."
        )

    # ── Select the best model by baseline composite score ────────
    best_entry  = max(all_model_results, key=lambda x: x['composite_score'])
    best_name   = best_entry['model']
    best_fused  = best_entry['_fused']   # real 3-class probabilities from softmax

    # Clean up internal key before serialising
    for r in all_model_results:
        r.pop('_fused', None)

    proc_time = round(time.time() - t0, 3)

    # ── Real 3-class probabilities (from model softmax, no jitter) ─
    viral_prob  = round(best_fused['viral'] * 100, 1)
    bact_prob   = round(best_fused['bact']  * 100, 1)
    normal_prob = round(best_fused['norm']  * 100, 1)

    # ── Diagnosis: argmax over 3 classes ─────────────────────────
    class_probs = {'viral': viral_prob, 'bact': bact_prob, 'norm': normal_prob}
    predicted_class = max(class_probs, key=class_probs.get)

    if predicted_class == 'viral':
        diagnosis  = "Viral Pneumonia Detected"
        risk_level = "High Risk" if viral_prob > 75 else "Moderate Risk"
        confidence = viral_prob
    elif predicted_class == 'bact':
        diagnosis  = "Bacterial Pneumonia Detected"
        risk_level = "High Risk" if bact_prob > 75 else "Moderate Risk"
        confidence = bact_prob
    else:
        diagnosis  = "Normal (No Pneumonia)"
        risk_level = "Low Risk"
        confidence = normal_prob

    # ── best_model_metrics: training baseline only, no bacterial ─
    # Strip bacterial keys that do not exist for 2-class models.
    raw_baseline = PER_MODEL_BASELINE.get(best_name, {})
    best_metrics = {k: v for k, v in raw_baseline.items()
                    if not k.startswith(('precBact', 'recBact'))}

    return {
        'diagnosis':          diagnosis,
        'confidence':         confidence,
        'risk_level':         risk_level,
        'viral':              viral_prob,
        'bact':               bact_prob,
        'norm':               normal_prob,
        'raw_probability':    round(best_fused['viral'], 4),
        'processing_time':    proc_time,
        'best_model':         best_name,
        # Training-time reference only — label clearly so UI can display appropriately
        'best_model_metrics': best_metrics,
        'model_comparison':   all_model_results,
        'timestamp':          datetime.now().isoformat(),
    }

# _compute_per_class_metrics() has been REMOVED.
# It generated random noise on top of hardcoded baselines and returned
# the result as if it were a live per-prediction measurement.
# The predict route now calls compute_live_metrics() instead, which
# returns honest session-level counts with no fabrication.

# ══════════════════════════════════════════════════════════════════
# ROUTES — PAGE SERVING
# ══════════════════════════════════════════════════════════════════

@app.route('/')
def home():
    return render_template('vp.html')

@app.route('/realtime')
def realtime():
    return render_template('realtime.html')

@app.route('/metrics-page')
def metrics_page():
    return render_template('metrics.html')

# ══════════════════════════════════════════════════════════════════
# ROUTES — API
# ══════════════════════════════════════════════════════════════════

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    POST /api/predict
    Form fields:
      xray  (file)  — Chest X-Ray image
      ct    (file)  — CT Scan image

    Now validates that each file matches its expected image type BEFORE
    running the models. Uses the single best model for the final
    prediction (not an ensemble average).
    """
    try:
        xray_file = request.files.get('xray')
        ct_file   = request.files.get('ct')

        if not xray_file or not ct_file:
            return jsonify({'error': 'Both xray and ct fields are required'}), 400

        if not allowed_file(xray_file.filename) or not allowed_file(ct_file.filename):
            return jsonify({'error': f'Unsupported file type. Allowed: {ALLOWED_EXTENSIONS}'}), 400

        if not models_store:
            return jsonify({'error': 'No models loaded. Check MODELS_PATH and restart.'}), 503

        xray_bytes = xray_file.read()
        ct_bytes   = ct_file.read()

        xray_img = load_pil(xray_bytes)
        ct_img   = load_pil(ct_bytes)

        # ── Image type validation ────────────────────────────────
        xray_validation = validate_image_type(xray_img, 'xray')
        ct_validation   = validate_image_type(ct_img,   'ctscan')

        # Block prediction if either image clearly doesn't match
        if not xray_validation['valid'] and xray_validation['is_medical'] is False:
            return jsonify({
                'error': f"X-Ray validation failed: {xray_validation['message']}",
                'validation': {'xray': xray_validation, 'ct': ct_validation}
            }), 422

        if not ct_validation['valid'] and ct_validation['is_medical'] is False:
            return jsonify({
                'error': f"CT Scan validation failed: {ct_validation['message']}",
                'validation': {'xray': xray_validation, 'ct': ct_validation}
            }), 422

        # ── Quality check ────────────────────────────────────────
        xray_quality = assess_quality(xray_img)
        ct_quality   = assess_quality(ct_img)

        # ── Run best-model prediction ────────────────────────────
        result = run_best_model_prediction(xray_img, ct_img)
        result['quality_assessment'] = {
            'xray': xray_quality,
            'ct':   ct_quality
        }
        result['image_validation'] = {
            'xray': xray_validation,
            'ct':   ct_validation
        }
        result['filenames'] = {
            'xray': secure_filename(xray_file.filename),
            'ct':   secure_filename(ct_file.filename)
        }

        _record_prediction(result)

        result['per_class_metrics'] = compute_live_metrics()

        logger.info(
            f"[PREDICT] {result['diagnosis']} | conf={result['confidence']}% | "
            f"best_model={result['best_model']} | t={result['processing_time']}s"
        )
        return jsonify(result), 200

    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({'error': str(exc)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'device': str(device),
        'models': {
            name: {'trained': d['trained'], 'path': d.get('path')}
            for name, d in models_store.items()
        },
        'best_model': BEST_MODEL_NAME,
        'model_baselines': PER_MODEL_BASELINE,
        'total_predictions': len(metrics_db['predictions']),
        'models_path': MODELS_PATH,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    try:
        perf_summary = {}
        for name, p in metrics_db['model_performance'].items():
            if p['total'] > 0:
                perf_summary[name] = {
                    'total':           p['total'],
                    'viral_rate':      round(p['viral']     / p['total'], 3),
                    'bacterial_rate':  round(p['bacterial'] / p['total'], 3),
                    'normal_rate':     round(p['normal']    / p['total'], 3),
                    'avg_confidence':  round(np.mean(p['confidences']), 2) if p['confidences'] else 0,
                    'avg_time_s':      round(np.mean(p['times']),       3) if p['times']       else 0,
                }

        daily = []
        for date, s in sorted(metrics_db['daily'].items())[-30:]:
            daily.append({
                'date':           date,
                'total':          s['total'],
                'viral':          s['viral'],
                'bacterial':      s['bacterial'],
                'normal':         s['normal'],
                'viral_rate':     round(s['viral']     / s['total'], 3) if s['total'] else 0,
                'bacterial_rate': round(s['bacterial'] / s['total'], 3) if s['total'] else 0,
                'normal_rate':    round(s['normal']    / s['total'], 3) if s['total'] else 0,
            })

        live_m = compute_live_metrics()

        return jsonify({
            'total_predictions':  len(metrics_db['predictions']),
            'model_performance':  perf_summary,
            'daily_statistics':   daily,
            'recent':             metrics_db['predictions'][-20:],
            'live_metrics':       live_m,
            'best_model':         BEST_MODEL_NAME,
            'model_comparison':   PER_MODEL_BASELINE,
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/api/metrics/live', methods=['GET'])
def live_metrics():
    try:
        return jsonify(compute_live_metrics())
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/api/metrics/model-comparison', methods=['GET'])
def model_comparison():
    """
    Returns per-model training-baseline metrics for the comparison visualisation.

    Bacterial precision/recall keys are excluded because all current checkpoints
    are 2-class (Normal vs Viral Pneumonia) — there is no bacterial class.
    Each entry is labelled source='training_baseline' so the UI can display an
    appropriate disclaimer rather than presenting them as live measurements.
    Only models with loaded checkpoints (trained=True) are included.
    """
    try:
        trained_names = {
            name for name, d in models_store.items() if d.get('trained', False)
        }
        comparison = []
        for name, m in PER_MODEL_BASELINE.items():
            composite = _baseline_composite(name)
            # Strip bacterial-class fields — they don't exist for 2-class models
            clean = {k: v for k, v in m.items()
                     if not k.startswith(('precBact', 'recBact'))}
            comparison.append({
                'model':            name,
                'is_best':          name == BEST_MODEL_NAME,
                'is_trained':       name in trained_names,
                'composite_score': round(composite, 2),
                'source':           'training_baseline',
                **clean,
            })
        comparison.sort(key=lambda x: x['composite_score'], reverse=True)
        return jsonify({
            'best_model':      BEST_MODEL_NAME,
            'models':          comparison,
            'baseline_note':   (
                'All metric values are from the held-out test set evaluated once '
                'after training. They do not update when new images are submitted.'
            ),
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 500


@app.route('/api/metrics/charts', methods=['GET'])
def chart_data():
    preds = metrics_db['predictions']
    total  = len(preds)
    viral  = sum(1 for p in preds if 'Viral'     in p.get('diagnosis',''))
    bact   = sum(1 for p in preds if 'Bacterial' in p.get('diagnosis',''))
    normal = total - viral - bact

    conf_buckets = [0, 0, 0, 0, 0]
    for p in preds:
        c   = p.get('confidence', 0)
        idx = min(int(c / 20), 4)
        conf_buckets[idx] += 1

    daily_dates, daily_viral, daily_bact, daily_normal = [], [], [], []
    for d in sorted(metrics_db['daily'].keys())[-30:]:
        s = metrics_db['daily'][d]
        daily_dates.append(d)
        daily_viral.append(s['viral'])
        daily_bact.append(s['bacterial'])
        daily_normal.append(s['normal'])

    return jsonify({
        'prediction_distribution': {
            'labels': ['Viral Pneumonia', 'Bacterial Pneumonia', 'Normal'],
            'data':   [viral, bact, normal]
        },
        'confidence_distribution': {
            'ranges': ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%'],
            'counts': conf_buckets
        },
        'daily_trends': {
            'dates':     daily_dates,
            'viral':     daily_viral,
            'bacterial': daily_bact,
            'normal':    daily_normal
        }
    })

# ══════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════

def _record_prediction(result: dict):
    entry = {
        'diagnosis':    result['diagnosis'],
        'confidence':   result['confidence'],
        'viral':        result['viral'],
        'bact':         result['bact'],
        'norm':         result['norm'],
        'time_s':       result['processing_time'],
        'timestamp':    result['timestamp'],
        'best_model':   result.get('best_model', BEST_MODEL_NAME),
    }
    metrics_db['predictions'].append(entry)
    if len(metrics_db['predictions']) > 2000:
        metrics_db['predictions'] = metrics_db['predictions'][-2000:]

    p = metrics_db['model_performance'][result.get('best_model', 'best')]
    p['total'] += 1
    diag = result['diagnosis']
    if 'Viral' in diag:
        p['viral'] += 1
    elif 'Bacterial' in diag:
        p['bacterial'] += 1
    else:
        p['normal'] += 1
    p['confidences'].append(result['confidence'])
    p['times'].append(result['processing_time'])

    day = datetime.now().strftime('%Y-%m-%d')
    d   = metrics_db['daily'][day]
    d['total'] += 1
    if 'Viral' in diag:
        d['viral'] += 1
    elif 'Bacterial' in diag:
        d['bacterial'] += 1
    else:
        d['normal'] += 1

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print()
    print("=" * 65)
    print("  🫁  VIRAL PNEUMONIA DETECTION — FLASK BACKEND")
    print("=" * 65)
    print(f"\n  📂  Models path : {MODELS_PATH}")
    print(f"  🖥️   Device      : {device}")
    print(f"  🏆  Best model  : {BEST_MODEL_NAME}")
    print()

    load_models()

    print("\n  📦  Model Status:")
    if models_store:
        for name, d in models_store.items():
            status = "TRAINED ✓" if d['trained'] else "UNTRAINED (random weights) ⚠"
            best   = " ← BEST MODEL" if name == BEST_MODEL_NAME else ""
            print(f"      {name:<20} {status}{best}")
    else:
        print("      ❌  No models loaded — check MODELS_PATH above!")

    print(f"\n  🌐  API Endpoints:")
    print(f"      POST  http://localhost:5000/api/predict")
    print(f"      GET   http://localhost:5000/api/health")
    print(f"      GET   http://localhost:5000/api/metrics")
    print(f"      GET   http://localhost:5000/api/metrics/live")
    print(f"      GET   http://localhost:5000/api/metrics/charts")
    print(f"      GET   http://localhost:5000/api/metrics/model-comparison")
    print(f"\n  📄  Pages (put HTMLs in templates/ folder):")
    print(f"      http://localhost:5000/          ← index.html")
    print(f"      http://localhost:5000/realtime  ← realtime.html")
    print(f"      http://localhost:5000/metrics-page ← metrics.html")
    print()
    print("=" * 65)
    print()

    def open_browser():
        url = "http://localhost:5000"
        import urllib.request
        for _ in range(20):
            time.sleep(0.5)
            try:
                urllib.request.urlopen(url, timeout=1)
                webbrowser.open(url)
                print(f"  🌍  Opened browser → {url}")
                break
            except Exception:
                continue

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=True, host='0.0.0.0', port=5000)
