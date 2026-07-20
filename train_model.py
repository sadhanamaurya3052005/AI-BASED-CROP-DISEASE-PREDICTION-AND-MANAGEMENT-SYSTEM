"""
train_model.py — Train a TensorFlow CNN Model on PlantVillage Dataset
Downloads the dataset automatically and trains a MobileNetV2-based classifier
for 38 plant disease classes + healthy plants.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, callbacks
import matplotlib.pyplot as plt
import json

# ─── Configuration ───
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
DATASET_DIR = os.path.join(os.path.dirname(__file__), 'plantvillage_dataset')
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'saved_model')
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 60)
print("🌾 Plant Disease Classifier Training")
print("=" * 60)

# ─── Download PlantVillage Dataset ───
print("\n📥 Downloading PlantVillage dataset (this may take a while)...")
try:
    import kagglehub
    path = kagglehub.dataset_download("emmarex/plantdisease")
    print(f"✅ Dataset downloaded to: {path}")
    
    # The dataset structure is: plantdisease/.../PlantVillage/
    # Find the actual image directory
    import glob
    
    # Look for train/valid/test split
    train_dir = None
    valid_dir = None
    
    # Check common structures
    possible_dirs = [
        os.path.join(path, 'PlantVillage'),
        path,
    ]
    
    for base in possible_dirs:
        if os.path.exists(base):
            # Check for subdirectories (class folders)
            contents = os.listdir(base)
            # Filter out non-directory files
            subdirs = [d for d in contents if os.path.isdir(os.path.join(base, d))]
            if len(subdirs) > 5:  # Has class folders directly
                train_dir = base
                valid_dir = base  # Same dir, we'll split with validation_split
                break
            # Check for train/valid/test split
            for split in ['train', 'valid', 'test']:
                sp = os.path.join(base, split)
                if os.path.isdir(sp):
                    if split == 'train':
                        train_dir = sp
                    elif split in ['valid', 'val', 'validation']:
                        valid_dir = sp
    
    if train_dir is None:
        # Fallback: just use the whole dataset
        train_dir = path
        valid_dir = None
    
    print(f"📁 Training data: {train_dir}")
    if valid_dir:
        print(f"📁 Validation data: {valid_dir}")
    else:
        print("📁 No validation split found, using 20% of training data for validation")

except ImportError:
    print("⚠️  kagglehub not installed. Installing...")
    os.system('pip install kagglehub')
    print("❌ Please run this script again after kagglehub is installed.")
    exit(1)
except Exception as e:
    print(f"❌ Failed to download dataset: {e}")
    print("Using alternative approach...")
    
    # Check if there's already data in the project
    local_data = os.path.join(os.path.dirname(__file__), 'PROJECT VALID')
    if os.path.exists(local_data) and len(os.listdir(local_data)) > 0:
        print(f"📁 Using local validation data from: {local_data}")
        # We'll need to download separately
    else:
        print("❌ No dataset available. Please run this script when internet is available.")
        exit(1)

print("\n🔍 Scanning dataset classes...")

def load_dataset(data_dir, validation_split=0.2):
    """Load dataset from directory structure."""
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_gen, val_gen

# Load datasets
if valid_dir:
    # Use separate validation directory
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    if os.path.isdir(valid_dir) and len(os.listdir(valid_dir)) > 2:
        val_gen = val_datagen.flow_from_directory(
            valid_dir,
            target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
    else:
        # Split training data
        train_gen, val_gen = load_dataset(train_dir)
else:
    train_gen, val_gen = load_dataset(train_dir)

# Get class names
class_names = list(train_gen.class_indices.keys())
num_classes = len(class_names)
print(f"\n📊 Found {num_classes} classes:")
for i, name in enumerate(class_names):
    print(f"   {i}: {name}")

# Save class names for inference
class_mapping = {i: name for i, name in enumerate(class_names)}
with open(os.path.join(MODEL_DIR, 'class_names.json'), 'w') as f:
    json.dump(class_mapping, f)
print(f"\n💾 Saved class mapping to {MODEL_DIR}/class_names.json")

# ─── Build Model (Transfer Learning with MobileNetV2) ───
print("\n🧠 Building MobileNetV2-based model...")

base_model = applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze base model initially

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─── Callbacks ───
callbacks_list = [
    callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, 'best_model.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
]

# ─── Train Phase 1 (Frozen Base) ───
print("\n" + "=" * 60)
print("🏋️ Phase 1: Training classifier (frozen backbone)")
print("=" * 60)

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks_list,
    verbose=1
)

# ─── Fine-tune Phase 2 (Unfreeze Top Layers) ───
print("\n" + "=" * 60)
print("🏋️ Phase 2: Fine-tuning top layers")
print("=" * 60)

base_model.trainable = True
# Freeze early layers, fine-tune later ones
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=8,
    callbacks=callbacks_list,
    verbose=1
)

# ─── Save Final Model ───
model.save(os.path.join(MODEL_DIR, 'plant_disease_model.keras'))
model.save(os.path.join(MODEL_DIR, 'plant_disease_model.h5'))

# Convert to TFLite for faster inference
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open(os.path.join(MODEL_DIR, 'model.tflite'), 'wb') as f:
    f.write(tflite_model)

print(f"\n✅ Model saved to {MODEL_DIR}/")
print(f"   - plant_disease_model.keras (Keras format)")
print(f"   - plant_disease_model.h5 (H5 format)")
print(f"   - model.tflite (TFLite optimized)")

# ─── Evaluate ───
print("\n" + "=" * 60)
print("📊 Final Evaluation")
print("=" * 60)

val_acc = max(history2.history['val_accuracy'] + history1.history['val_accuracy'])
print(f"🎯 Best Validation Accuracy: {val_acc:.2%}")

# ─── Plot Training History ───
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
all_acc = history1.history['accuracy'] + history2.history['accuracy']
all_val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
plt.plot(all_acc, label='Training Accuracy')
plt.plot(all_val_acc, label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
all_loss = history1.history['loss'] + history2.history['loss']
all_val_loss = history1.history['val_loss'] + history2.history['val_loss']
plt.plot(all_loss, label='Training Loss')
plt.plot(all_val_loss, label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'))
print(f"📈 Training plot saved to {MODEL_DIR}/training_history.png")
plt.close()

print("\n🎉 Training complete! Model is ready for deployment.")
print("Run: python app.py")

