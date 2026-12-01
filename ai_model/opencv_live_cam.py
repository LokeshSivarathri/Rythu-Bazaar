"""
==============================================================================
Rythu Bazaar — Standalone Real-Time OpenCV Camera Pipeline
==============================================================================
Description:
    This script runs an interactive real-time computer vision pipeline
    using your webcam and the trained Convolutional Neural Network (CNN).

Pipeline Steps:
    1. Initialize Camera: Connect to webcam using cv2.VideoCapture(0).
    2. Preprocess Frame:
       - Crop / resize frame to 224x224 pixels.
       - Convert color space from BGR (OpenCV default) to RGB.
       - Normalize pixel values from [0, 255] to [0.0, 1.0].
    3. Run CNN Inference:
       - Expand tensor dimension to (1, 224, 224, 3).
       - Predict vegetable class and calculate confidence percentage.
    4. Render Output:
       - Draw Rythu Bazaar green scanning HUD and targeting box.
       - Overlay predicted Vegetable Name & Confidence % using cv2.putText().
       - Display output window using cv2.imshow(). Press 'q' to exit.

Usage:
    python opencv_live_cam.py
==============================================================================
"""

import os
import sys
import json
import time
import numpy as np

# Suppress TensorFlow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import tensorflow as tf
from tensorflow import keras

# ------------------------------------------------------------------------------
# 1. Configuration & Path Resolution
# ------------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "vegetable_cnn_model.h5")
INDICES_PATH = os.path.join(SCRIPT_DIR, "class_indices.json")

# Fallback classes list in case class_indices.json is not yet created
DEFAULT_CLASSES = [
    "Bean", "Bitter_Gourd", "Bottle_Gourd", "Brinjal", "Broccoli",
    "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cucumber",
    "Papaya", "Potato", "Pumpkin", "Radish", "Tomato"
]

# Friendly Telugu & English names dictionary for local market display
VEGETABLE_DETAILS = {
    "Bean": {"telugu": "చిక్కుడుకాయ (Chikkudukaya)", "color": (46, 139, 87)},
    "Bitter_Gourd": {"telugu": "కాకరకాయ (Kakarakaya)", "color": (34, 139, 34)},
    "Bottle_Gourd": {"telugu": "సొరకాయ (Sorakaya)", "color": (50, 205, 50)},
    "Brinjal": {"telugu": "వంకాయ (Vankaya)", "color": (128, 0, 128)},
    "Broccoli": {"telugu": "బ్రోకలీ (Broccoli)", "color": (0, 100, 0)},
    "Cabbage": {"telugu": "క్యాబేజీ (Cabbage)", "color": (107, 142, 35)},
    "Capsicum": {"telugu": "బెంగళూరు మిరప (Capsicum)", "color": (34, 139, 34)},
    "Carrot": {"telugu": "క్యారెట్ (Carrot)", "color": (0, 140, 255)},
    "Cauliflower": {"telugu": "కాలీఫ్లవర్ (Cauliflower)", "color": (220, 220, 220)},
    "Cucumber": {"telugu": "దోసకాయ (Dosakaya)", "color": (60, 179, 113)},
    "Papaya": {"telugu": "బొప్పాయి (Boppayi)", "color": (0, 165, 255)},
    "Potato": {"telugu": "బంగాళాదుంప (Bangaladumpa)", "color": (180, 150, 100)},
    "Pumpkin": {"telugu": "గుమ్మడికాయ (Gummadikaya)", "color": (0, 128, 255)},
    "Radish": {"telugu": "ముల్లంగి (Mullangi)", "color": (240, 240, 240)},
    "Tomato": {"telugu": "టమాట (Tomato)", "color": (0, 0, 255)},
}


# ------------------------------------------------------------------------------
# 2. Load Trained AI Model & Class Index Mapping
# ------------------------------------------------------------------------------
def load_ai_model():
    """Loads the trained .h5 model and class labels."""
    print("=" * 70)
    print(" Rythu Bazaar — Loading AI Computer Vision Model...")
    print("=" * 70)
    
    # 1. Load Class Names
    classes = DEFAULT_CLASSES
    if os.path.exists(INDICES_PATH):
        try:
            with open(INDICES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "classes" in data:
                    classes = data["classes"]
                elif "index_to_class" in data:
                    classes = [data["index_to_class"][str(i)] for i in range(len(data["index_to_class"]))]
            print(f" Loaded {len(classes)} classes from {INDICES_PATH}")
        except Exception as e:
            print(f"⚠️ Error reading class indices, using default list: {e}")
    else:
        print("ℹ️ class_indices.json not found yet; using default 15 vegetable classes.")

    # 2. Load Model Weights
    if not os.path.exists(MODEL_PATH):
        print("\n❌ Model file not found at:", MODEL_PATH)
        print("➡️ Please train the model first by running: python train_cnn.py")
        print("=" * 70)
        return None, classes

    print(f" Loading model from: {MODEL_PATH} ...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print(" Model loaded successfully and ready for inference!")
        return model, classes
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None, classes


# ------------------------------------------------------------------------------
# 3. OpenCV Frame Preprocessing
# ------------------------------------------------------------------------------
def preprocess_frame(frame):
    """
    Step 2: Preprocess Frame
    - Resizes to (224, 224)
    - Converts color space from BGR to RGB
    - Normalizes pixel values to [0.0, 1.0]
    """
    # Resize frame to expected CNN input dimension
    resized = cv2.resize(frame, (224, 224))
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize pixel values
    normalized = rgb.astype(np.float32) / 255.0
    
    # Expand dims to batch shape: (1, 224, 224, 3)
    tensor = np.expand_dims(normalized, axis=0)
    return tensor


# ------------------------------------------------------------------------------
# 4. HUD & Overlay Drawing Helper
# ------------------------------------------------------------------------------
def draw_rythu_hud(frame, vegetable_name, confidence, fps):
    """
    Renders a clean, agricultural-green themed Rythu Bazaar HUD overlay.
    """
    h, w, _ = frame.shape
    
    # Green accent color (BGR format: #28A745 -> B=69, G=167, R=40)
    market_green = (69, 167, 40)
    dark_green = (25, 100, 30)
    white = (255, 255, 255)
    yellow = (0, 230, 255)
    
    # 1. Top Header Banner
    cv2.rectangle(frame, (0, 0), (w, 50), dark_green, -1)
    cv2.putText(
        frame,
        "RYTHU BAZAAR - AI VEGETABLE SCANNER",
        (15, 32),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        white,
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (w - 110, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        yellow,
        2,
        cv2.LINE_AA
    )

    # 2. Center Scanning Reticle Box
    box_size = min(h, w) // 2
    x1 = (w - box_size) // 2
    y1 = (h - box_size) // 2 + 10
    x2 = x1 + box_size
    y2 = y1 + box_size
    
    # Draw corner brackets for high-tech scanning look
    line_len = 30
    thick = 3
    # Top-Left
    cv2.line(frame, (x1, y1), (x1 + line_len, y1), market_green, thick)
    cv2.line(frame, (x1, y1), (x1, y1 + line_len), market_green, thick)
    # Top-Right
    cv2.line(frame, (x2, y1), (x2 - line_len, y1), market_green, thick)
    cv2.line(frame, (x2, y1), (x2, y1 + line_len), market_green, thick)
    # Bottom-Left
    cv2.line(frame, (x1, y2), (x1 + line_len, y2), market_green, thick)
    cv2.line(frame, (x1, y2), (x1, y2 - line_len), market_green, thick)
    # Bottom-Right
    cv2.line(frame, (x2, y2), (x2 - line_len, y2), market_green, thick)
    cv2.line(frame, (x2, y2), (x2, y2 - line_len), market_green, thick)

    # Scanning Prompt
    cv2.putText(
        frame,
        "Place Vegetable Inside Box",
        (x1 + 10, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        market_green,
        2,
        cv2.LINE_AA
    )

    # 3. Bottom Prediction Banner Card
    card_y = h - 90
    # Semi-transparent dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, card_y), (w, h), (15, 25, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Display prediction if confident
    clean_name = vegetable_name.replace("_", " ")
    detail = VEGETABLE_DETAILS.get(vegetable_name, {"telugu": "", "color": market_green})
    
    if confidence >= 40.0:
        pred_text = f"Vegetable: {clean_name}"
        conf_text = f"Confidence: {confidence:.1f}%"
        cv2.putText(frame, pred_text, (20, card_y + 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, (50, 255, 120), 2, cv2.LINE_AA)
        cv2.putText(frame, conf_text, (20, card_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2, cv2.LINE_AA)
        
        # Draw confidence bar
        bar_x = w - 240
        bar_y = card_y + 40
        bar_w = 200
        bar_h = 16
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
        fill_w = int((confidence / 100.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), market_green, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), white, 1)
    else:
        cv2.putText(frame, "Status: Scanning for vegetable...", (20, card_y + 45), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)

    # Footer instruction
    cv2.putText(frame, "Press 'q' to Quit", (w - 180, card_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------
# 5. Main Real-Time Camera Loop
# ------------------------------------------------------------------------------
def run_live_cam():
    # Load AI Model
    model, classes = load_ai_model()
    if model is None:
        print("\n❌ Cannot start camera without model. Please run train_cnn.py first.")
        return

    # Step 1: Initialize Camera
    print(" Connecting to camera (cv2.VideoCapture(0))...")
    cap = cv2.VideoCapture(0)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("⚠️ Warning: Webcam index 0 could not be opened.")
        print(" Attempting camera index 1...")
        cap = cv2.VideoCapture(1)

    virtual_mode = False
    sample_images = []
    
    if not cap.isOpened():
        print("\n⚠️ No physical webcam found on this device.")
        print("💡 Switching to Interactive Virtual Camera Demo using sample vegetable images")
        print("   so you can experience the real-time OpenCV HUD and CNN inference!")
        virtual_mode = True
        
        # Collect sample images from Reference Datasets
        ref_dir = os.path.join(SCRIPT_DIR, "..", "Reference Datasets")
        if os.path.exists(ref_dir):
            for veg in classes:
                veg_folder = os.path.join(ref_dir, veg)
                if os.path.isdir(veg_folder):
                    files = [f for f in os.listdir(veg_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if files:
                        sample_images.append((veg, os.path.join(veg_folder, files[0])))
        if not sample_images:
            print("❌ Error: No webcam and no reference images found.")
            return

    # Set camera resolution (optional, recommended 640x480 or 1280x720)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    window_name = "Rythu Bazaar — AI Vegetable Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    print("\n Real-time camera feed active!")
    print("👉 Press 'q' key in the video window to exit.")
    if virtual_mode:
        print("👉 Press SPACE key to advance to next vegetable sample!")
    
    prev_time = time.time()
    predicted_label = "Scanning..."
    confidence_score = 0.0
    frame_count = 0
    sample_idx = 0
    
    try:
        while True:
            if virtual_mode:
                # Load sample image in virtual camera mode
                sample_veg, sample_path = sample_images[sample_idx % len(sample_images)]
                frame = cv2.imread(sample_path)
                if frame is None:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                else:
                    frame = cv2.resize(frame, (640, 480))
                ret = True
                # Auto-cycle every 90 frames (~3 seconds)
                if frame_count % 90 == 0 and frame_count > 0:
                    sample_idx += 1
            else:
                ret, frame = cap.read()

            if not ret or frame is None:
                print("⚠️ Failed to grab frame from webcam. Retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1
            
            # Run inference every 2 frames to ensure smooth 30+ FPS video display
            if frame_count % 2 == 0:
                # Step 2: Preprocess frame (resize 224x224, BGR->RGB, normalize)
                tensor = preprocess_frame(frame)
                
                # Step 3: Run CNN Inference
                predictions = model.predict(tensor, verbose=0)[0]
                best_idx = int(np.argmax(predictions))
                confidence_score = float(predictions[best_idx]) * 100.0
                
                if best_idx < len(classes):
                    predicted_label = classes[best_idx]
                else:
                    predicted_label = "Unknown"

            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            # Step 4: Render Output HUD
            draw_rythu_hud(frame, predicted_label, confidence_score, fps)

            # Display in real-time window
            cv2.imshow(window_name, frame)

            # Check if user pressed 'q' to quit or spacebar to cycle in demo mode
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("\n Exiting OpenCV camera window...")
                break
            elif key == 32 and virtual_mode:  # Spacebar
                sample_idx += 1

    except KeyboardInterrupt:
        print("\n Process interrupted by user.")
    finally:
        # Cleanup resources
        if cap is not None and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        print(" Camera released and all OpenCV windows closed.")


if __name__ == "__main__":
    run_live_cam()
