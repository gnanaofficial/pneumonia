"""
LOCAL FLASK BACKEND - Viral Pneumonia Detection
Loads PyTorch models from Google Drive Desktop
Runs on: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS






import os
import io
import json
import logging
import cv2
import numpy as np
from datetime import datetime
from collections import defaultdict
from PIL import Image
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import transforms, models as torch_models
from efficientnet_pytorch import EfficientNet
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns


# ══════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════

# ⚠️ UPDATE THIS PATH to your Google Drive folder
# Examples:
#   Windows: r'G:\My Drive\viralpneumonia\models'
#   Mac:     '/Users/YourName/Google Drive/My Drive/viralpneumonia/models'
#   Linux:   '/home/YourName/Google Drive/viralpneumonia/models'

GOOGLE_DRIVE_MODELS_PATH = r'G:\My Drive\viralpneumonia\models'

# Model filenames
MODEL_FILES = {
    'densenet121':    'DenseNet121_best.pth',
    'resnet50':       'ResNet50_best.pth',
    'efficientnetb4': 'EfficientNetB4_best.pth',
}

# Build full paths
MODEL_PATHS = {
    name: os.path.join(GOOGLE_DRIVE_MODELS_PATH, filename)
    for name, filename in MODEL_FILES.items()
}

# ══════════════════════════════════════════════════════════
# SETUP
# ══════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
@app.route('/')
def home():
    return render_template('viral-pneumonia-homepage.html')

@app.route('/homepage')
def homepage():
    return render_template('viral-pneumonia-homepage.html')

@app.route('/upload')
def upload_page():
    return render_template('upload.html')

@app.route('/metrics_dashboard')
def metrics_dashboard():
    return render_template('metrics_dashboard.html')

@app.route('/models')
def models_page():
    return render_template('deep-learning-models.html')

@app.route('/multimodal')
def multimodal():
    return render_template('multi-modality.html')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMG_SIZE = 224
NUM_CLASSES = 2

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

if device.type == 'cpu':
    logger.warning("⚠️  Running on CPU - predictions will be slower")
    logger.warning("   For faster inference, use a GPU or run on Colab")

os.makedirs('uploads', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

models_store = {}

# Metrics
metrics_db = {
    'predictions': [],
    'model_performance': defaultdict(lambda: {
        'total_predictions': 0,
        'positive_predictions': 0,
        'negative_predictions': 0,
        'avg_confidence': [],
        'avg_processing_time': [],
        'modality_count': defaultdict(int)
    }),
    'daily_stats': defaultdict(lambda: {'count': 0, 'positive': 0, 'negative': 0})
}

# ══════════════════════════════════════════════════════════
# TRANSFORMS
# ══════════════════════════════════════════════════════════

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

transform_effnet = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ══════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def check_image_quality(image_array):
    """Image quality assessment"""
    issues = []
    quality_score = 100.0
    metrics = {}

    h, w = image_array.shape[:2]
    metrics['resolution'] = f"{h}x{w}"
    if h < 224 or w < 224:
        issues.append("Resolution too low (minimum 224x224)")
        quality_score -= 30

    mean_brightness = np.mean(image_array)
    metrics['brightness'] = float(mean_brightness)
    if mean_brightness < 0.1:
        issues.append("Image too dark")
        quality_score -= 20
    elif mean_brightness > 0.9:
        issues.append("Image overexposed")
        quality_score -= 20

    std_dev = np.std(image_array)
    metrics['contrast'] = float(std_dev)
    if std_dev < 0.05:
        issues.append("Low contrast")
        quality_score -= 15

    gray = cv2.cvtColor((image_array * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    metrics['sharpness'] = float(laplacian_var)
    if laplacian_var < 100:
        issues.append("Image blurry")
        quality_score -= 25

    noise_estimate = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    noise_level = np.mean(np.abs(gray.astype(float) - noise_estimate.astype(float)))
    metrics['noise_level'] = float(noise_level)
    if noise_level > 15:
        issues.append("High noise")
        quality_score -= 10

    is_valid = quality_score >= 50
    metrics['quality_score'] = quality_score
    return is_valid, quality_score, issues, metrics


def preprocess_image(image_bytes):
    """Preprocess image for PyTorch model"""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    original_size = image.size
    img_array = np.array(image, dtype=np.float32) / 255.0
    is_valid, quality_score, issues, quality_metrics = check_image_quality(img_array)
    quality_metrics['original_size'] = f"{original_size[0]}x{original_size[1]}"
    return image, is_valid, quality_score, issues, quality_metrics


# ══════════════════════════════════════════════════════════
# MODEL BUILDERS
# ══════════════════════════════════════════════════════════

def build_densenet121(num_classes=2):
    """PyTorch DenseNet121"""
    model = torch_models.densenet121(weights='IMAGENET1K_V1')
    in_f  = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(in_f),
        nn.Dropout(p=0.5),
        nn.Linear(in_f, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, num_classes)
    )
    return model


def build_resnet50(num_classes=2):
    """PyTorch ResNet50"""
    model = torch_models.resnet50(weights='IMAGENET1K_V2')
    in_f  = model.fc.in_features
    model.fc = nn.Sequential(
        nn.BatchNorm1d(in_f),
        nn.Dropout(p=0.5),
        nn.Linear(in_f, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, num_classes)
    )
    return model


def build_efficientnetb4(num_classes=2):
    """PyTorch EfficientNetB4"""
    model = EfficientNet.from_pretrained('efficientnet-b4')
    in_f  = model._fc.in_features
    model._dropout = nn.Dropout(p=0.5)
    model._fc = nn.Sequential(
        nn.Linear(in_f, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, num_classes)
    )
    return model


model_builders = {
    'densenet121':    build_densenet121,
    'resnet50':       build_resnet50,
    'efficientnetb4': build_efficientnetb4
}


# ══════════════════════════════════════════════════════════
# LOAD MODELS FROM GOOGLE DRIVE
# ══════════════════════════════════════════════════════════

def load_all_models():
    """Load all PyTorch models from Google Drive"""
    global models_store
    
    logger.info(f"Looking for models in: {GOOGLE_DRIVE_MODELS_PATH}")
    
    if not os.path.exists(GOOGLE_DRIVE_MODELS_PATH):
        logger.error(f"❌ Google Drive path not found: {GOOGLE_DRIVE_MODELS_PATH}")
        logger.error("   Make sure Google Drive Desktop is installed and synced!")
        logger.error("   Update GOOGLE_DRIVE_MODELS_PATH in the script.")
        return
    
    for model_name, model_path in MODEL_PATHS.items():
        try:
            logger.info(f"Loading {model_name}...")
            
            # Build model architecture
            model = model_builders[model_name](NUM_CLASSES)
            
            # Load trained weights
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict)
                model.to(device)
                model.eval()
                
                models_store[model_name] = {
                    'model': model,
                    'trained': True,
                    'architecture': model_name.upper(),
                    'path': model_path
                }
                logger.info(f"✓ {model_name} loaded (TRAINED) from Drive")
            else:
                logger.warning(f"⚠️  {model_path} not found in Google Drive")
                logger.warning(f"   Using untrained model for {model_name}")
                model.to(device)
                model.eval()
                models_store[model_name] = {
                    'model': model,
                    'trained': False,
                    'architecture': model_name.upper(),
                    'path': None
                }
                
        except Exception as e:
            logger.error(f"❌ Error loading {model_name}: {e}")
            model = model_builders[model_name](NUM_CLASSES)
            model.to(device)
            model.eval()
            models_store[model_name] = {
                'model': model,
                'trained': False,
                'architecture': model_name.upper(),
                'path': None
            }


# ══════════════════════════════════════════════════════════
# PREDICTION FUNCTIONS
# ══════════════════════════════════════════════════════════

def ensemble_predict(pil_image):
    """Ensemble prediction using all 3 models"""
    weights = {'densenet121': 0.35, 'resnet50': 0.30, 'efficientnetb4': 0.35}
    predictions = []
    start = datetime.now()

    with torch.no_grad():
        for model_name, model_data in models_store.items():
            try:
                model = model_data['model']
                
                if model_name == 'efficientnetb4':
                    img_tensor = transform_effnet(pil_image).unsqueeze(0).to(device)
                else:
                    img_tensor = transform(pil_image).unsqueeze(0).to(device)
                
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                probability = float(probs[0][1])
                
                predictions.append({
                    'model': model_name,
                    'probability': probability,
                    'weight': weights[model_name],
                    'weighted_contribution': probability * weights[model_name]
                })
                
            except Exception as e:
                logger.error(f"Error in {model_name}: {e}")

    ensemble_prob = sum(p['weighted_contribution'] for p in predictions)
    processing_time = (datetime.now() - start).total_seconds()
    return ensemble_prob, predictions, processing_time


def single_model_predict(pil_image, model_name):
    """Single model prediction"""
    start = datetime.now()
    model = models_store[model_name]['model']
    
    with torch.no_grad():
        if model_name == 'efficientnetb4':
            img_tensor = transform_effnet(pil_image).unsqueeze(0).to(device)
        else:
            img_tensor = transform(pil_image).unsqueeze(0).to(device)
        
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        probability = float(probs[0][1])
    
    processing_time = (datetime.now() - start).total_seconds()
    return probability, processing_time


def update_metrics(prediction_data):
    """Update metrics database"""
    metrics_db['predictions'].append(prediction_data)
    if len(metrics_db['predictions']) > 1000:
        metrics_db['predictions'] = metrics_db['predictions'][-1000:]

    model_type = prediction_data.get('model_type', 'ensemble')
    perf = metrics_db['model_performance'][model_type]
    perf['total_predictions'] += 1
    
    if prediction_data['diagnosis'] == 'Viral Pneumonia Detected':
        perf['positive_predictions'] += 1
    else:
        perf['negative_predictions'] += 1
    
    perf['avg_confidence'].append(prediction_data['confidence'])
    perf['avg_processing_time'].append(prediction_data['processing_time'])
    perf['modality_count'][prediction_data['modality']] += 1

    date_key = datetime.now().strftime('%Y-%m-%d')
    metrics_db['daily_stats'][date_key]['count'] += 1
    if prediction_data['diagnosis'] == 'Viral Pneumonia Detected':
        metrics_db['daily_stats'][date_key]['positive'] += 1
    else:
        metrics_db['daily_stats'][date_key]['negative'] += 1


# ══════════════════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════════════════

@app.route('/predict', methods=['POST'])
def predict():
    """Multi-modality prediction endpoint"""
    try:
        start_time = datetime.now()
        logger.info("📨 Prediction request received")

        xray_file = request.files.get('xray')
        ct_file   = request.files.get('ct')
        model_type = request.form.get('model_type', 'ensemble').lower()

        if not xray_file or not ct_file:
            return jsonify({'error': 'Both xray and ct images required'}), 400
        
        if not allowed_file(xray_file.filename) or not allowed_file(ct_file.filename):
            return jsonify({'error': 'Invalid file format. Allowed: png, jpg, jpeg'}), 400
        
        if model_type not in ['ensemble', 'densenet121', 'resnet50', 'efficientnetb4']:
            return jsonify({'error': 'Invalid model type'}), 400

        xray_img, v1, s1, i1, m1 = preprocess_image(xray_file.read())
        ct_img,   v2, s2, i2, m2 = preprocess_image(ct_file.read())

        if not v1 or not v2:
            return jsonify({
                'error': 'Image quality check failed',
                'quality_assessment': {
                    'xray': {'score': s1, 'issues': i1},
                    'ct':   {'score': s2, 'issues': i2}
                }
            }), 400

        if model_type == 'ensemble':
            prob1, preds1, t1 = ensemble_predict(xray_img)
            prob2, preds2, t2 = ensemble_predict(ct_img)
            probability  = (prob1 + prob2) / 2
            model_preds  = preds1 + preds2
            proc_time    = t1 + t2
        else:
            p1, t1 = single_model_predict(xray_img, model_type)
            p2, t2 = single_model_predict(ct_img,   model_type)
            probability = (p1 + p2) / 2
            proc_time   = t1 + t2
            model_preds = [{
                'model': model_type,
                'xray_prob': p1,
                'ct_prob': p2,
                'combined': probability
            }]

        if probability > 0.5:
            diagnosis  = "Viral Pneumonia Detected"
            confidence = probability
            risk_level = "High Risk" if probability > 0.8 else "Moderate Risk"
        else:
            diagnosis  = "Normal (No Pneumonia)"
            confidence = 1 - probability
            risk_level = "Low Risk"

        total_time = (datetime.now() - start_time).total_seconds()
        
        result = {
            'diagnosis':         diagnosis,
            'confidence':        round(float(confidence), 4),
            'risk_level':        risk_level,
            'raw_probability':   round(float(probability), 4),
            'modality':          'xray+ct',
            'model_type':        model_type,
            'model_predictions': model_preds,
            'quality_assessment': {
                'xray': {'score': float(s1), 'issues': i1, 'metrics': m1},
                'ct':   {'score': float(s2), 'issues': i2, 'metrics': m2}
            },
            'processing_time': round(total_time, 3),
            'timestamp':       datetime.now().isoformat(),
            'filename': {
                'xray': secure_filename(xray_file.filename),
                'ct':   secure_filename(ct_file.filename)
            }
        }

        update_metrics(result)
        logger.info(f"✓ {diagnosis} ({confidence:.1%}) in {total_time:.2f}s")
        return jsonify(result)

    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get performance metrics"""
    try:
        summary = {
            'total_predictions': len(metrics_db['predictions']),
            'model_performance': {},
            'recent_predictions': metrics_db['predictions'][-20:],
            'daily_statistics': []
        }
        
        for model_name, perf in metrics_db['model_performance'].items():
            if perf['total_predictions'] > 0:
                summary['model_performance'][model_name] = {
                    'total_predictions':   perf['total_predictions'],
                    'positive_rate':       perf['positive_predictions'] / perf['total_predictions'],
                    'negative_rate':       perf['negative_predictions'] / perf['total_predictions'],
                    'avg_confidence':      round(np.mean(perf['avg_confidence']), 3) if perf['avg_confidence'] else 0,
                    'avg_processing_time': round(np.mean(perf['avg_processing_time']), 3) if perf['avg_processing_time'] else 0,
                    'modality_breakdown':  dict(perf['modality_count'])
                }
        
        for date_str, stats in sorted(metrics_db['daily_stats'].items())[-30:]:
            summary['daily_statistics'].append({
                'date': date_str,
                'total': stats['count'],
                'positive': stats['positive'],
                'negative': stats['negative'],
                'positive_rate': stats['positive'] / stats['count'] if stats['count'] > 0 else 0
            })
        
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/metrics/charts', methods=['GET'])
def get_chart_data():
    """Get chart data"""
    try:
        chart_data = {
            'prediction_distribution': {'labels': ['Viral Pneumonia', 'Normal'], 'data': []},
            'model_comparison': {'models': [], 'avg_confidence': [], 'processing_time': []},
            'modality_usage': {'labels': [], 'data': []},
            'daily_trends': {'dates': [], 'positive': [], 'negative': [], 'total': []},
            'confidence_distribution': {
                'ranges': ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'],
                'counts': [0, 0, 0, 0, 0]
            }
        }
        
        tp = sum(p['positive_predictions'] for p in metrics_db['model_performance'].values())
        tn = sum(p['negative_predictions'] for p in metrics_db['model_performance'].values())
        chart_data['prediction_distribution']['data'] = [tp, tn]

        for mn, perf in metrics_db['model_performance'].items():
            if perf['total_predictions'] > 0:
                chart_data['model_comparison']['models'].append(mn)
                chart_data['model_comparison']['avg_confidence'].append(
                    round(np.mean(perf['avg_confidence']), 3) if perf['avg_confidence'] else 0)
                chart_data['model_comparison']['processing_time'].append(
                    round(np.mean(perf['avg_processing_time']), 3) if perf['avg_processing_time'] else 0)

        modality_counts = defaultdict(int)
        for pred in metrics_db['predictions']:
            modality_counts[pred.get('modality', 'unknown')] += 1
        chart_data['modality_usage']['labels'] = list(modality_counts.keys())
        chart_data['modality_usage']['data']   = list(modality_counts.values())

        for date_str, stats in sorted(metrics_db['daily_stats'].items())[-30:]:
            chart_data['daily_trends']['dates'].append(date_str)
            chart_data['daily_trends']['positive'].append(stats['positive'])
            chart_data['daily_trends']['negative'].append(stats['negative'])
            chart_data['daily_trends']['total'].append(stats['count'])

        for pred in metrics_db['predictions']:
            conf = pred['confidence']
            idx = min(int(conf / 0.2), 4)
            chart_data['confidence_distribution']['counts'][idx] += 1

        return jsonify(chart_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/models_info', methods=['GET'])
def get_models_info():

    """Get model information"""
    model_info = {}
    for name, data in models_store.items():
        model_info[name] = {
            'architecture': data['architecture'],
            'trained':      data['trained'],
            'status':       'ready',
            'path':         data.get('path', 'N/A'),
            'parameters':   {'densenet121': '~8M', 'resnet50': '~25M',
                            'efficientnetb4': '~19M'}.get(name, 'Unknown')
        }
    return jsonify(model_info)


@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({
        'status':            'healthy',
        'models_loaded':     len(models_store),
        'available_models':  list(models_store.keys()),
        'trained_models':    [n for n, d in models_store.items() if d['trained']],
        'total_predictions': len(metrics_db['predictions']),
        'device':            str(device),
        'google_drive_path': GOOGLE_DRIVE_MODELS_PATH,
        'timestamp':         datetime.now().isoformat()
    })


@app.route('/generate_charts', methods=['GET'])
def generate_charts():
    """Generate and save chart images"""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.facecolor'] = 'white'
        
        # Create charts directory
        charts_dir = 'charts'
        os.makedirs(charts_dir, exist_ok=True)
        
        # Get data
        tp = sum(p['positive_predictions'] for p in metrics_db['model_performance'].values())
        tn = sum(p['negative_predictions'] for p in metrics_db['model_performance'].values())
        
        # 1. Prediction Distribution Pie Chart
        fig, ax = plt.subplots(figsize=(8, 6))
        if tp + tn > 0:
            ax.pie([tp, tn], labels=['Viral Pneumonia', 'Normal'],
                   autopct='%1.1f%%', colors=['#ff6384', '#36a2eb'],
                   startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
            ax.set_title('Prediction Distribution', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, 'prediction_distribution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. Model Comparison Chart
        if metrics_db['model_performance']:
            models_list = []
            confidences = []
            times = []
            
            for model_name, perf in metrics_db['model_performance'].items():
                if perf['total_predictions'] > 0:
                    models_list.append(model_name.upper())
                    confidences.append(np.mean(perf['avg_confidence']) if perf['avg_confidence'] else 0)
                    times.append(np.mean(perf['avg_processing_time']) if perf['avg_processing_time'] else 0)
            
            if models_list:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                
                # Confidence
                bars1 = ax1.bar(models_list, confidences, color=['#4c72b0', '#dd8452', '#55a868'])
                ax1.set_ylabel('Average Confidence', fontsize=11, fontweight='bold')
                ax1.set_title('Model Confidence Comparison', fontsize=12, fontweight='bold')
                ax1.set_ylim(0, 1)
                ax1.grid(axis='y', alpha=0.3)
                for bar in bars1:
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
                
                # Processing Time
                bars2 = ax2.bar(models_list, times, color=['#4c72b0', '#dd8452', '#55a868'])
                ax2.set_ylabel('Processing Time (seconds)', fontsize=11, fontweight='bold')
                ax2.set_title('Model Speed Comparison', fontsize=12, fontweight='bold')
                ax2.grid(axis='y', alpha=0.3)
                for bar in bars2:
                    height = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}s', ha='center', va='bottom', fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(os.path.join(charts_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
                plt.close()
        
        # 3. Daily Trends
        if metrics_db['daily_stats']:
            dates = sorted(metrics_db['daily_stats'].keys())[-30:]
            positive = [metrics_db['daily_stats'][d]['positive'] for d in dates]
            negative = [metrics_db['daily_stats'][d]['negative'] for d in dates]
            total = [metrics_db['daily_stats'][d]['count'] for d in dates]
            
            if dates:
                fig, ax = plt.subplots(figsize=(14, 6))
                ax.plot(dates, positive, marker='o', label='Pneumonia', color='#ff6384', linewidth=2)
                ax.plot(dates, negative, marker='s', label='Normal', color='#36a2eb', linewidth=2)
                ax.plot(dates, total, marker='^', label='Total', color='#667eea', linewidth=2, linestyle='--')
                ax.set_xlabel('Date', fontsize=11, fontweight='bold')
                ax.set_ylabel('Number of Predictions', fontsize=11, fontweight='bold')
                ax.set_title('Daily Prediction Trends (Last 30 Days)', fontsize=14, fontweight='bold', pad=20)
                ax.legend(loc='best', fontsize=10)
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                plt.savefig(os.path.join(charts_dir, 'daily_trends.png'), dpi=150, bbox_inches='tight')
                plt.close()
        
        logger.info(f"✓ Charts generated in {charts_dir}/")
        
        return jsonify({
            'status': 'success',
            'message': 'Charts generated successfully',
            'charts': [
                'prediction_distribution.png',
                'model_comparison.png',
                'daily_trends.png'
            ],
            'location': os.path.abspath(charts_dir)
        })
        
    except Exception as e:
        logger.error(f"Error generating charts: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/charts/<filename>', methods=['GET'])
def serve_chart(filename):
    """Serve generated chart images"""
    try:
        charts_dir = 'charts'
        filepath = os.path.join(charts_dir, filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='image/png')
        else:
            return jsonify({'error': 'Chart not found'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 VIRAL PNEUMONIA DETECTION - LOCAL FLASK BACKEND")
    print("="*70)
    print(f"\n📂 Google Drive Models Path: {GOOGLE_DRIVE_MODELS_PATH}")
    print(f"🖥️  Device: {device}")
    
    load_all_models()
    
    print("\n📊 Model Status:")
    for name, data in models_store.items():
        status = "TRAINED ✓" if data['trained'] else "UNTRAINED ⚠"
        path = data.get('path', 'N/A')
        print(f"  • {name.upper()}: {status}")
        if data['trained']:
            print(f"    Path: {path}")
    
    print(f"\n🌐 Server starting at: http://localhost:5000")
    print(f"\n🔗 Endpoints:")
    print(f"   POST http://localhost:5000/predict")
    print(f"   GET  http://localhost:5000/health")
    print(f"   GET  http://localhost:5000/metrics")
    print(f"   GET  http://localhost:5000/metrics/charts")
    print(f"   GET  http://localhost:5000/models")
    print(f"   GET  http://localhost:5000/generate_charts      ← Generate chart images")
    print(f"   GET  http://localhost:5000/charts/<filename>    ← View chart images")
    
    print(f"\n📝 Update your HTML with:")
    print(f"   const API_URL = 'http://localhost:5000';")
    
    print("\n" + "="*70)
  
    app.run(debug=True, host='0.0.0.0', port=5000)
    
