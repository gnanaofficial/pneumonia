"""
Flask Backend - X-Ray + CT Scan Pneumonia Detection
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras import layers
from tensorflow.keras.applications import DenseNet121
import os
from werkzeug.utils import secure_filename
from PIL import Image
import io
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static')
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

IMG_HEIGHT = 224
IMG_WIDTH = 224
MODEL_PATH = 'models/pneumonia_xray_ct_model.h5'

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('static', exist_ok=True)

model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_bytes, target_size=(IMG_HEIGHT, IMG_WIDTH)):
   # """Preprocess image for model input"""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image = image.resize(target_size)
        img_array = np.array(image, dtype=np.float32) / 255.0
        return img_array
    except Exception as e:
        logger.error(f"Error preprocessing: {e}")
        raise

def create_xray_ct_model():
   # """Create X-Ray + CT multi-modal model"""
    logger.info("Creating X-Ray + CT model...")
    
    # X-Ray branch
    xray_input = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='xray_input')
    xray_base = DenseNet121(include_top=False, weights='imagenet', 
                            input_tensor=xray_input, pooling=None)
    
    for layer in xray_base.layers[:-30]:
        layer.trainable = False
    
    x1 = xray_base.output
    x1 = layers.GlobalAveragePooling2D(name='xray_gap')(x1)
    x1 = layers.BatchNormalization(name='xray_bn1')(x1)
    x1 = layers.Dropout(0.5, name='xray_dropout1')(x1)
    x1 = layers.Dense(512, activation='relu', name='xray_dense1')(x1)
    x1 = layers.BatchNormalization(name='xray_bn2')(x1)
    x1 = layers.Dropout(0.3, name='xray_dropout2')(x1)
    xray_features = layers.Dense(256, activation='relu', name='xray_features')(x1)
    
    # CT scan branch
    ct_input = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='ct_input')
    ct_base = DenseNet121(include_top=False, weights='imagenet',
                          input_tensor=ct_input, pooling=None)
    
    for layer in ct_base.layers[:-30]:
        layer.trainable = False
    
    x2 = ct_base.output
    x2 = layers.GlobalAveragePooling2D(name='ct_gap')(x2)
    x2 = layers.BatchNormalization(name='ct_bn1')(x2)
    x2 = layers.Dropout(0.5, name='ct_dropout1')(x2)
    x2 = layers.Dense(512, activation='relu', name='ct_dense1')(x2)
    x2 = layers.BatchNormalization(name='ct_bn2')(x2)
    x2 = layers.Dropout(0.3, name='ct_dropout2')(x2)
    ct_features = layers.Dense(256, activation='relu', name='ct_features')(x2)
    
    # Fusion layer
    concatenated = layers.Concatenate(name='fusion')([xray_features, ct_features])
    x = layers.Dense(256, activation='relu', name='fusion_dense1')(concatenated)
    x = layers.BatchNormalization(name='fusion_bn1')(x)
    x = layers.Dropout(0.5, name='fusion_dropout1')(x)
    x = layers.Dense(128, activation='relu', name='fusion_dense2')(x)
    x = layers.Dropout(0.3, name='fusion_dropout2')(x)
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=[xray_input, ct_input], outputs=output, 
                  name='XRay_CT_Pneumonia_Detector')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    
    logger.info("✓ Model created successfully")
    return model

def load_or_create_model():
    #"""Load trained model or create new one"""
    global model
    
    try:
        if os.path.exists(MODEL_PATH):
            logger.info(f"Loading model from {MODEL_PATH}")
            model = load_model(MODEL_PATH)
            logger.info("✓ Trained model loaded")
            return True
        else:
            logger.warning("⚠ No trained model found. Creating demo model...")
            model = create_xray_ct_model()
            logger.info("✓ Demo model created (UNTRAINED)")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        model = create_xray_ct_model()
        return False

is_trained = load_or_create_model()

@app.route('/')
def index():
   # """Serve main page"""
    return send_from_directory('static', 'index.html')

@app.route('/predict', methods=['POST'])
def predict():
    #"""Handle prediction requests"""
    try:
        logger.info("📨 Received prediction request")
        
        if 'xray' not in request.files or 'ct' not in request.files:
            return jsonify({'error': 'Both X-ray and CT scan images required'}), 400
        
        xray_file = request.files['xray']
        ct_file = request.files['ct']
        
        if xray_file.filename == '' or ct_file.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        if not (allowed_file(xray_file.filename) and allowed_file(ct_file.filename)):
            return jsonify({'error': 'Invalid file format'}), 400
        
        # Process images
        logger.info("🔄 Processing X-ray...")
        xray_img = preprocess_image(xray_file.read())
        
        logger.info("🔄 Processing CT scan...")
        ct_img = preprocess_image(ct_file.read())
        
        # Prepare batches
        xray_batch = np.expand_dims(xray_img, axis=0)
        ct_batch = np.expand_dims(ct_img, axis=0)
        
        # Predict
        logger.info("🤖 Making prediction...")
        prediction = model.predict([xray_batch, ct_batch], verbose=0)
        probability = float(prediction[0][0])
        
        if probability > 0.5:
            result = "Viral Pneumonia"
            confidence = probability
        else:
            result = "Normal"
            confidence = 1 - probability
        
        logger.info(f"✓ Result: {result} (Confidence: {confidence:.2%})")
        
        return jsonify({
            'prediction': result,
            'confidence': float(confidence),
            'raw_probability': float(probability),
            'model_trained': is_trained
        })
    
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}", exc_info=True)
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
   # """Health check"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_trained': os.path.exists(MODEL_PATH)
    })

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 X-RAY + CT SCAN PNEUMONIA DETECTION SYSTEM")
    print("="*70)
    print(f"📍 Server: http://localhost:5000")
    print(f"🤖 Model: {'TRAINED ✓' if is_trained else 'UNTRAINED ⚠'}")
    if not is_trained:
        print(f"⚠️  Run 'python train_model.py' to train the model")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)