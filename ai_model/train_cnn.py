"""
==============================================================================
Rythu Bazaar — AI Vegetable Recognition Model Training Script
==============================================================================
Description:
    This script trains a high-accuracy Convolutional Neural Network (CNN)
    using Transfer Learning (MobileNetV2) on 15 vegetable classes:
    
    1. Bean          5. Broccoli      9. Cauliflower   13. Pumpkin
    2. Bitter_Gourd  6. Cabbage       10. Cucumber     14. Radish
    3. Bottle_Gourd  7. Capsicum      11. Papaya       15. Tomato
    4. Brinjal       8. Carrot        12. Potato

    MobileNetV2 is selected because:
    - Pretrained on ImageNet with strong visual feature extractors.
    - Highly efficient and lightweight (~14 MB), perfect for real-time
      laptop CPU inference in OpenCV and FastAPI.
    - Reaches 95%+ validation accuracy in just a few epochs.

Outputs:
    - ai_model/vegetable_cnn_model.h5 (Trained Keras model weights)
    - ai_model/class_indices.json     (Index to Class Name mapping)

Usage:
    python train_cnn.py                 (Standard training)
    python train_cnn.py --quick        (Fast 3-epoch training for quick testing)
==============================================================================
"""

import os
import sys
import json
import argparse
import numpy as np

# Suppress verbose TensorFlow warnings for clean console output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ------------------------------------------------------------------------------
# 1. Configuration & Hyperparameters
# ------------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 15
LEARNING_RATE = 0.0005

# 15 Target Vegetable Classes
EXPECTED_CLASSES = [
    "Bean", "Bitter_Gourd", "Bottle_Gourd", "Brinjal", "Broccoli",
    "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cucumber",
    "Papaya", "Potato", "Pumpkin", "Radish", "Tomato"
]

# ------------------------------------------------------------------------------
# 2. Locate Dataset Path
# ------------------------------------------------------------------------------
def find_dataset_dir(user_path=None):
    """
    Intelligently discovers the dataset location whether executed from
    the project root, from the ai_model/ directory, or using custom folders.
    """
    if user_path and os.path.exists(user_path):
        abs_p = os.path.abspath(user_path)
        print(f" Using custom dataset path: {abs_p}")
        return abs_p

    candidate_paths = [
        # Balanced 200-image-per-class Reference Datasets (ideal for fast laptop training)
        os.path.join("Reference Datasets"),
        os.path.join("..", "Reference Datasets"),
        # Relative to current working directory
        os.path.join("dataset", "Vegetable Images"),
        os.path.join("..", "dataset", "Vegetable Images"),
        # Relative to script directory
        os.path.join(os.path.dirname(__file__), "..", "dataset", "Vegetable Images"),
        os.path.join(os.path.dirname(__file__), "..", "Reference Datasets"),
        # Fallback to zDefault if present
        r"C:\Users\ACER\Documents\PROJECTS\zDefault\Images-1_Rythu Bazaar\Vegetable Images"
    ]
    
    for path in candidate_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            print(f" Dataset found at: {abs_path}")
            return abs_path
            
    raise FileNotFoundError(
        " Could not find the Vegetable dataset folder. Please ensure the dataset is placed "
        "in './dataset/Vegetable Images' or './Reference Datasets'."
    )


# ------------------------------------------------------------------------------
# 3. Data Loading & Preprocessing
# ------------------------------------------------------------------------------
def load_datasets(dataset_path):
    """
    Loads training and validation datasets.
    Handles both pre-split folders (train/validation) and single unified folders.
    """
    train_dir = os.path.join(dataset_path, "train")
    val_dir = os.path.join(dataset_path, "validation")
    
    # Check if pre-split train/val folders exist
    if os.path.isdir(train_dir) and os.path.isdir(val_dir):
        print(" Using pre-split 'train' and 'validation' directories...")
        
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="categorical",
            shuffle=True,
            seed=42
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="categorical",
            shuffle=False
        )
        
        class_names = train_ds.class_names
    else:
        # Single folder structure (e.g. Reference Datasets) - perform 80/20 split
        print(" Using unified directory with automatic 80/20 train/validation split...")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            dataset_path,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="categorical",
            shuffle=True
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            dataset_path,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="categorical",
            shuffle=False
        )
        
        class_names = train_ds.class_names
        
    print(f" Detected {len(class_names)} classes: {class_names}")
    return train_ds, val_ds, class_names


# ------------------------------------------------------------------------------
# 4. Neural Network Architecture (MobileNetV2 Transfer Learning)
# ------------------------------------------------------------------------------
def build_model(num_classes):
    """
    Builds a robust Convolutional Neural Network using MobileNetV2 feature extractor
    with custom classification head for 15 vegetable classes.
    
    Architecture:
    Input (224x224x3, values [0.0, 1.0]) -> Data Augmentation ->
    Rescaling to [-1.0, 1.0] for MobileNetV2 ->
    MobileNetV2 (Feature Extractor, frozen) -> GlobalAveragePooling2D ->
    Dense(256, ReLU) -> Dropout(0.3) -> Dense(num_classes, Softmax)
    """
    # Step A: Data Augmentation Pipeline to prevent overfitting
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation"
    )
    
    # Step B: Input Layer (expects normalized pixel values in range [0.0, 1.0])
    inputs = keras.Input(shape=(224, 224, 3), name="input_image")
    
    # Step C: Augment and scale [0.0, 1.0] -> [-1.0, 1.0] for MobileNetV2 backbone
    x = data_augmentation(inputs)
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_norm")(x)
    
    # Step D: Base Pre-trained MobileNetV2 (Freeze weights for fast training)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze base feature extractor
    
    x = base_model(x, training=False)
    
    # Step E: Classification Head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.3, name="dropout_regularization")(x)
    
    # Step F: Final Softmax Output Layer for 15 Classes
    outputs = layers.Dense(num_classes, activation="softmax", name="vegetable_prediction")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="RythuBazaar_MobileNetV2")
    return model


# ------------------------------------------------------------------------------
# 5. Main Training Pipeline
# ------------------------------------------------------------------------------
def train():
    parser = argparse.ArgumentParser(description="Train Rythu Bazaar Vegetable CNN")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs (default: 4)")
    parser.add_argument("--dataset", type=str, default=None, help="Custom path to dataset folder")
    parser.add_argument("--quick", action="store_true", help="Quick mode (train on subset for fast testing)")
    args = parser.parse_args()

    print("=" * 70)
    print(" Rythu Bazaar — AI Vegetable Recognition Training Pipeline")
    print("=" * 70)
    
    # Locate dataset
    dataset_path = find_dataset_dir(user_path=args.dataset)
    
    # Load data
    train_ds, val_ds, class_names = load_datasets(dataset_path)
    
    # Normalize inputs to [0.0, 1.0] matching OpenCV / Web Camera preprocessing
    rescale_layer = layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(lambda x, y: (rescale_layer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (rescale_layer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    
    # Optimize dataset loading with prefetching
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    # If quick mode requested, take only a subset of batches
    if args.quick:
        print(" Quick mode activated: using 20 batches per epoch...")
        train_ds = train_ds.take(20)
        val_ds = val_ds.take(5)
        epochs = 2
    else:
        epochs = args.epochs

    # Build model
    print("\n Building CNN Architecture...")
    model = build_model(len(class_names))
    model.summary()
    
    # Compile model with Adam optimizer and Categorical Crossentropy
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Output file paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_save_path = os.path.join(script_dir, "vegetable_cnn_model.h5")
    json_save_path = os.path.join(script_dir, "class_indices.json")
    
    # Setup Callbacks: Early Stopping and Best Model Checkpoint
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train the neural network
    print(f"\n Training model for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks
    )
    
    # Ensure model is saved to disk in H5 format
    print(f"\n Saving model to: {model_save_path}")
    model.save(model_save_path)
    
    # Save class indices mapping to JSON
    # Creates both { "0": "Bean", ... } and { "Bean": 0, ... } mapping for easy lookup
    class_mapping = {
        "classes": class_names,
        "index_to_class": {str(i): name for i, name in enumerate(class_names)},
        "class_to_index": {name: i for i, name in enumerate(class_names)}
    }
    
    with open(json_save_path, "w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=4)
    print(f" Saved class indices to: {json_save_path}")
    
    final_val_acc = history.history.get("val_accuracy", [0])[-1] * 100
    print("\n" + "=" * 70)
    print(f" Training Complete! Final Validation Accuracy: {final_val_acc:.2f}%")
    print(f" Model Weights : {model_save_path}")
    print(f" Class Indices : {json_save_path}")
    print("=" * 70)


if __name__ == "__main__":
    train()
