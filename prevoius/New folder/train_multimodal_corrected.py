"""
Multi-Modal Training Script for Viral Pneumonia Detection
Trains models using BOTH Chest X-Ray and CT Scan datasets simultaneously
CORRECTED VERSION - Fixed Windows paths
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras import layers, Input
from tensorflow.keras.applications import DenseNet121, ResNet50, EfficientNetB4
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os
import numpy as np

# Configuration
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 16  # Smaller batch for dual inputs
EPOCHS = 50
LEARNING_RATE = 0.0001

# ========== CORRECTED WINDOWS PATHS ==========
# Use raw strings (r'') or forward slashes for Windows paths

# Chest X-Ray Dataset
XRAY_TRAIN_DIR = r'C:\viralpneumonia\archive (2)\chest_xray\chest_xray\train'
XRAY_VAL_DIR = r'C:\viralpneumonia\archive (2)\chest_xray\chest_xray\val'

# CT Scan Dataset (AFTER YOU RUN split_ct_dataset.py)
CT_TRAIN_DIR = r'CC:\viralpneumonia\archive (2)\Data\organized\train'
CT_VAL_DIR = r'C:\viralpneumonia\archive (2)\Data\organized\val'

# NOTE: Your CT dataset needs train/val split first!
# If you only have COVID/non-COVID folders, run split_ct_dataset.py first

# Both datasets MUST have this structure:
# train/
#   ├── NORMAL/
#   └── PNEUMONIA/
# val/
#   ├── NORMAL/
#   └── PNEUMONIA/
# =============================================

# Create models directory
os.makedirs('models', exist_ok=True)

class DualModalityGenerator(tf.keras.utils.Sequence):
    """
    Custom generator that yields paired X-ray and CT images
    """
    def __init__(self, xray_gen, ct_gen):
        self.xray_gen = xray_gen
        self.ct_gen = ct_gen
        self.batch_size = xray_gen.batch_size
        
    def __len__(self):
        return min(len(self.xray_gen), len(self.ct_gen))
    
    def __getitem__(self, idx):
        # Get batches from both generators
        xray_batch, xray_labels = self.xray_gen[idx]
        ct_batch, ct_labels = self.ct_gen[idx]
        
        # Use labels from X-ray (they should match)
        return [xray_batch, ct_batch], xray_labels
    
    def on_epoch_end(self):
        self.xray_gen.on_epoch_end()
        self.ct_gen.on_epoch_end()

def create_data_generators():
    """Create augmented data generators for both modalities"""
    print("\n📊 Creating data generators for X-Ray and CT datasets...")
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # No augmentation for validation
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # X-Ray generators
    xray_train_gen = train_datagen.flow_from_directory(
        XRAY_TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True,
        seed=42
    )
    
    xray_val_gen = val_datagen.flow_from_directory(
        XRAY_VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    # CT Scan generators
    ct_train_gen = train_datagen.flow_from_directory(
        CT_TRAIN_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True,
        seed=42  # Same seed for matching pairs
    )
    
    ct_val_gen = val_datagen.flow_from_directory(
        CT_VAL_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    # Create dual-modality generators
    train_dual_gen = DualModalityGenerator(xray_train_gen, ct_train_gen)
    val_dual_gen = DualModalityGenerator(xray_val_gen, ct_val_gen)
    
    print(f"✓ X-Ray Training samples: {xray_train_gen.samples}")
    print(f"✓ X-Ray Validation samples: {xray_val_gen.samples}")
    print(f"✓ CT Training samples: {ct_train_gen.samples}")
    print(f"✓ CT Validation samples: {ct_val_gen.samples}")
    print(f"✓ Classes: {xray_train_gen.class_indices}")
    
    return train_dual_gen, val_dual_gen, xray_train_gen.samples

def create_callbacks(model_name):
    """Create training callbacks"""
    checkpoint = ModelCheckpoint(
        f'models/pneumonia_{model_name}_multimodal.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    return [checkpoint, early_stop, reduce_lr]

def create_multimodal_densenet121():
    """Multi-modal DenseNet121: Separate branches for X-ray and CT"""
    print("\n" + "="*60)
    print("Creating Multi-Modal DenseNet121...")
    print("="*60)
    
    # X-Ray input branch
    xray_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='xray_input')
    xray_base = DenseNet121(include_top=False, weights='imagenet')(xray_input)
    xray_features = layers.GlobalAveragePooling2D()(xray_base)
    
    # CT Scan input branch
    ct_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='ct_input')
    ct_base = DenseNet121(include_top=False, weights='imagenet')(ct_input)
    ct_features = layers.GlobalAveragePooling2D()(ct_base)
    
    # Merge features from both modalities
    merged = layers.concatenate([xray_features, ct_features])
    
    # Classification head
    x = layers.BatchNormalization()(merged)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=[xray_input, ct_input], outputs=output)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    print(f"✓ Model created with {model.count_params():,} parameters")
    return model

def create_multimodal_resnet50():
    """Multi-modal ResNet50: Separate branches for X-ray and CT"""
    print("\n" + "="*60)
    print("Creating Multi-Modal ResNet50...")
    print("="*60)
    
    # X-Ray input branch
    xray_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='xray_input')
    xray_base = ResNet50(include_top=False, weights='imagenet')(xray_input)
    xray_features = layers.GlobalAveragePooling2D()(xray_base)
    
    # CT Scan input branch
    ct_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='ct_input')
    ct_base = ResNet50(include_top=False, weights='imagenet')(ct_input)
    ct_features = layers.GlobalAveragePooling2D()(ct_base)
    
    # Merge features
    merged = layers.concatenate([xray_features, ct_features])
    
    # Classification head
    x = layers.BatchNormalization()(merged)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=[xray_input, ct_input], outputs=output)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    print(f"✓ Model created with {model.count_params():,} parameters")
    return model

def create_multimodal_efficientnetb4():
    """Multi-modal EfficientNetB4: Separate branches for X-ray and CT"""
    print("\n" + "="*60)
    print("Creating Multi-Modal EfficientNetB4...")
    print("="*60)
    
    # X-Ray input branch
    xray_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='xray_input')
    xray_base = EfficientNetB4(include_top=False, weights='imagenet')(xray_input)
    xray_features = layers.GlobalAveragePooling2D()(xray_base)
    
    # CT Scan input branch
    ct_input = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name='ct_input')
    ct_base = EfficientNetB4(include_top=False, weights='imagenet')(ct_input)
    ct_features = layers.GlobalAveragePooling2D()(ct_base)
    
    # Merge features
    merged = layers.concatenate([xray_features, ct_features])
    
    # Classification head
    x = layers.BatchNormalization()(merged)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=[xray_input, ct_input], outputs=output)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    print(f"✓ Model created with {model.count_params():,} parameters")
    return model

def train_model(model, model_name, train_gen, val_gen, steps_per_epoch):
    """Train a multi-modal model"""
    print("\n" + "="*60)
    print(f"Training Multi-Modal {model_name.upper()}...")
    print("="*60)
    
    callbacks = create_callbacks(model_name)
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch // BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\n✓ {model_name.upper()} training complete!")
    print(f"✓ Model saved to: models/pneumonia_{model_name}_multimodal.h5")
    
    # Print final metrics
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_auc = history.history['auc'][-1]
    print(f"\nFinal Training Accuracy: {final_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"Final AUC: {final_auc:.4f}")
    
    return history

def main():
    """Main training pipeline for multi-modal models"""
    print("\n" + "="*80)
    print("🚀 MULTI-MODAL VIRAL PNEUMONIA DETECTION - TRAINING PIPELINE")
    print("="*80)
    print("Training models on BOTH X-Ray and CT Scan datasets")
    
    # Check if datasets exist
    required_dirs = [XRAY_TRAIN_DIR, XRAY_VAL_DIR, CT_TRAIN_DIR, CT_VAL_DIR]
    missing_dirs = [d for d in required_dirs if not os.path.exists(d)]
    
    if missing_dirs:
        print("\n❌ ERROR: Dataset directories not found!")
        print("Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")
        print("\n⚠️  IMPORTANT: Your CT dataset needs train/val split!")
        print("If your CT folder only has 'COVID' and 'non-COVID' folders:")
        print("  1. Run: python split_ct_dataset.py")
        print("  2. Update CT_TRAIN_DIR and CT_VAL_DIR to point to the split dataset")
        print("\nExpected structure for BOTH datasets:")
        print("  train/")
        print("    ├── NORMAL/")
        print("    └── PNEUMONIA/")
        print("  val/")
        print("    ├── NORMAL/")
        print("    └── PNEUMONIA/")
        return
    
    # Verify folder structure
    print("\n🔍 Verifying dataset structure...")
    for dir_name, dir_path in [('X-Ray Train', XRAY_TRAIN_DIR), 
                                 ('X-Ray Val', XRAY_VAL_DIR),
                                 ('CT Train', CT_TRAIN_DIR),
                                 ('CT Val', CT_VAL_DIR)]:
        normal_path = os.path.join(dir_path, 'NORMAL')
        pneumonia_path = os.path.join(dir_path, 'PNEUMONIA')
        
        if not os.path.exists(normal_path) or not os.path.exists(pneumonia_path):
            print(f"❌ {dir_name}: Missing NORMAL or PNEUMONIA folders")
            print(f"   Expected: {normal_path}")
            print(f"   Expected: {pneumonia_path}")
            return
        else:
            print(f"✓ {dir_name}: Structure OK")
    
    # Create data generators
    train_gen, val_gen, num_samples = create_data_generators()
    
    # Models to train
    models_to_train = {
        'densenet121': create_multimodal_densenet121,
        'resnet50': create_multimodal_resnet50,
        'efficientnetb4': create_multimodal_efficientnetb4
    }
    
    # Train each model
    results = {}
    for model_name, create_fn in models_to_train.items():
        try:
            print(f"\n\n{'='*80}")
            print(f"Starting Multi-Modal {model_name.upper()} training...")
            print('='*80)
            
            model = create_fn()
            
            # Print model architecture
            print("\n📋 Model Summary:")
            print(f"  • Inputs: X-Ray + CT Scan")
            print(f"  • Architecture: {model_name.upper()}")
            print(f"  • Total Parameters: {model.count_params():,}")
            
            history = train_model(model, model_name, train_gen, val_gen, num_samples)
            results[model_name] = history
            
            # Clear session to free memory
            tf.keras.backend.clear_session()
            
        except Exception as e:
            print(f"\n❌ Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary
    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    print("\n✅ Trained Multi-Modal Models:")
    for model_name in results.keys():
        print(f"  ✓ models/pneumonia_{model_name}_multimodal.h5")
    
    print("\n📊 These models accept BOTH X-Ray and CT images for prediction!")
    print("="*80)
    
    # Save training info
    info = {
        'models': list(results.keys()),
        'training_date': str(tf.timestamp()),
        'datasets': {
            'xray_train': XRAY_TRAIN_DIR,
            'xray_val': XRAY_VAL_DIR,
            'ct_train': CT_TRAIN_DIR,
            'ct_val': CT_VAL_DIR
        },
        'config': {
            'img_size': f"{IMG_HEIGHT}x{IMG_WIDTH}",
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'learning_rate': LEARNING_RATE
        }
    }
    
    with open('models/training_info.json', 'w') as f:
        import json
        json.dump(info, f, indent=2)
    
    print("\n✓ Training info saved to: models/training_info.json")

if __name__ == '__main__':
    # Check GPU availability
    print("\n🔍 Checking GPU availability...")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ Found {len(gpus)} GPU(s)")
        for gpu in gpus:
            print(f"  - {gpu}")
        # Enable memory growth to prevent OOM
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
                print(f"✓ Memory growth enabled for {gpu}")
            except:
                pass
    else:
        print("⚠ No GPU found, using CPU (training will be MUCH slower)")
        print("  Estimated time per model: 15-20 hours on CPU")
        print("  Consider using Google Colab for GPU access")
    
    print("\n" + "="*80)
    input("Press Enter to start training (or Ctrl+C to cancel)...")
    
    main()
