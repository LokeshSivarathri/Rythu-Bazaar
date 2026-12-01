"""
==============================================================================
Rythu Bazaar — FastAPI Backend Server
==============================================================================
Description:
    High-performance, beginner-friendly REST API for AI vegetable recognition.
    Enables real-time communication with the web frontend and desktop OpenCV.

Key Endpoints:
    - GET  /              : Health check & server status
    - GET  /classes       : List all 15 detectable vegetables & metadata
    - POST /predict       : Preprocess image & run CNN inference
    - POST /launch-opencv : Launch desktop OpenCV window with cv2.imshow()

Usage:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
==============================================================================
"""

import os
import sys
import io
import json
import base64
import subprocess
from typing import Optional, List, Dict, Any

# Suppress TensorFlow logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from PIL import Image
import cv2

from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import tensorflow as tf
from tensorflow import keras

#--------------------------------Registration And Login Import Packages-------------------------------------------
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from passlib.context import CryptContext
from database import init_db, get_db_connection
#--------------------------------Registration And Login Import Packages-------------------------------------------

# ------------------------------------------------------------------------------
# 1. Initialize FastAPI App & Enable CORS
# ------------------------------------------------------------------------------
app = FastAPI(
    title="Rythu Bazaar AI Vegetable Recognition API",
    description="Deep Learning API for vegetable detection in farmers' markets",
    version="1.0.0"
)

# Initialize MySQL database and 'users' table on startup
init_db()

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

class UserRegister(BaseModel):
    username: str
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

# Enable Cross-Origin Resource Sharing (CORS) for smooth frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows requests from Vercel, localhost, file://, etc.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# 2. Locate Paths & Load AI Model
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AI_MODEL_DIR = os.path.join(BASE_DIR, "..", "ai_model")
MODEL_PATH = os.path.join(AI_MODEL_DIR, "vegetable_cnn_model.h5")
INDICES_PATH = os.path.join(AI_MODEL_DIR, "class_indices.json")

# Default 15 Vegetable Classes
DEFAULT_CLASSES = [
    "Bean", "Bitter_Gourd", "Bottle_Gourd", "Brinjal", "Broccoli",
    "Cabbage", "Capsicum", "Carrot", "Cauliflower", "Cucumber",
    "Papaya", "Potato", "Pumpkin", "Radish", "Tomato"
]

# Rich metadata for Indian Rythu Bazaar experience
VEGETABLE_METADATA = {
    "Bean": {
        "telugu": "చిక్కుడుకాయ (Chikkudukaya)",
        "calories": "31 kcal / 100g",
        "nutrients": "Protein, Dietary Fiber, Vitamin K",
        "market_price": "₹40 - ₹60 / kg",
        "category": "Legumes"
    },
    "Bitter_Gourd": {
        "telugu": "కాకరకాయ (Kakarakaya)",
        "calories": "17 kcal / 100g",
        "nutrients": "Charantin, Vitamin C, Folate",
        "market_price": "₹35 - ₹50 / kg",
        "category": "Gourds"
    },
    "Bottle_Gourd": {
        "telugu": "సొరకాయ (Sorakaya)",
        "calories": "14 kcal / 100g",
        "nutrients": "High Water Content, Vitamin C, Potassium",
        "market_price": "₹20 - ₹35 / piece",
        "category": "Gourds"
    },
    "Brinjal": {
        "telugu": "వంకాయ (Vankaya)",
        "calories": "25 kcal / 100g",
        "nutrients": "Nasunin (Antioxidant), Manganese, Fiber",
        "market_price": "₹30 - ₹45 / kg",
        "category": "Nightshades"
    },
    "Broccoli": {
        "telugu": "బ్రోకలీ (Broccoli)",
        "calories": "34 kcal / 100g",
        "nutrients": "Sulforaphane, Vitamin C, Vitamin K",
        "market_price": "₹80 - ₹120 / kg",
        "category": "Cruciferous"
    },
    "Cabbage": {
        "telugu": "క్యాబేజీ (Cabbage)",
        "calories": "25 kcal / 100g",
        "nutrients": "Glucosinolates, Vitamin C, Vitamin B6",
        "market_price": "₹25 - ₹40 / kg",
        "category": "Cruciferous"
    },
    "Capsicum": {
        "telugu": "బెంగళూరు మిరప (Capsicum)",
        "calories": "20 kcal / 100g",
        "nutrients": "Capsanthin, Vitamin A, Vitamin C",
        "market_price": "₹50 - ₹70 / kg",
        "category": "Nightshades"
    },
    "Carrot": {
        "telugu": "క్యారెట్ (Carrot)",
        "calories": "41 kcal / 100g",
        "nutrients": "Beta-Carotene, Vitamin A, Biotin",
        "market_price": "₹45 - ₹65 / kg",
        "category": "Root Vegetables"
    },
    "Cauliflower": {
        "telugu": "కాలీఫ్లవర్ (Cauliflower)",
        "calories": "25 kcal / 100g",
        "nutrients": "Choline, Vitamin C, Dietary Fiber",
        "market_price": "₹30 - ₹50 / piece",
        "category": "Cruciferous"
    },
    "Cucumber": {
        "telugu": "దోసకాయ (Dosakaya)",
        "calories": "15 kcal / 100g",
        "nutrients": "Electrolytes, Silica, Vitamin K",
        "market_price": "₹20 - ₹35 / kg",
        "category": "Cucurbits"
    },
    "Papaya": {
        "telugu": "బొప్పాయి (Boppayi)",
        "calories": "43 kcal / 100g",
        "nutrients": "Papain Enzyme, Lycopene, Vitamin C",
        "market_price": "₹30 - ₹50 / kg",
        "category": "Fruits / Produce"
    },
    "Potato": {
        "telugu": "బంగాళాదుంప (Bangaladumpa)",
        "calories": "77 kcal / 100g",
        "nutrients": "Potassium, Carbohydrates, Vitamin B6",
        "market_price": "₹25 - ₹35 / kg",
        "category": "Tubers"
    },
    "Pumpkin": {
        "telugu": "గుమ్మడికాయ (Gummadikaya)",
        "calories": "26 kcal / 100g",
        "nutrients": "Alpha-Carotene, Potassium, Fiber",
        "market_price": "₹25 - ₹40 / kg",
        "category": "Cucurbits"
    },
    "Radish": {
        "telugu": "ముల్లంగి (Mullangi)",
        "calories": "16 kcal / 100g",
        "nutrients": "Anthocyanins, Vitamin C, Zinc",
        "market_price": "₹30 - ₹45 / bunch",
        "category": "Root Vegetables"
    },
    "Tomato": {
        "telugu": "టమాట (Tomato)",
        "calories": "18 kcal / 100g",
        "nutrients": "Lycopene, Vitamin C, Potassium",
        "market_price": "₹20 - ₹40 / kg",
        "category": "Nightshades"
    }
}

# Global variables for loaded model and classes
loaded_model = None
model_classes = DEFAULT_CLASSES


def get_model():
    """Lazy loader for Keras model."""
    global loaded_model, model_classes
    if loaded_model is not None:
        return loaded_model

    # Check for class_indices.json
    if os.path.exists(INDICES_PATH):
        try:
            with open(INDICES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "classes" in data:
                    model_classes = data["classes"]
                elif "index_to_class" in data:
                    model_classes = [data["index_to_class"][str(i)] for i in range(len(data["index_to_class"]))]
        except Exception as e:
            print(f"⚠️ Error reading class_indices.json: {e}")

    # Load Model
    if os.path.exists(MODEL_PATH):
        try:
            print(f" Loading CNN model from: {MODEL_PATH}")
            loaded_model = keras.models.load_model(MODEL_PATH)
            print(" Model loaded successfully into memory.")
        except Exception as e:
            print(f"❌ Failed to load model weights: {e}")
    else:
        print(f"⚠️ Warning: Model file not found at {MODEL_PATH}. Prediction endpoint will return mock/ready status until trained.")

    return loaded_model


# ------------------------------------------------------------------------------
# 3. Image Preprocessing Helpers
# ------------------------------------------------------------------------------
def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    """
    Standard preprocessing matching the training pipeline:
    1. Convert to RGB (in case of RGBA/Grayscale).
    2. Resize to 224x224.
    3. Normalize pixel values [0, 255] -> [0.0, 1.0].
    4. Expand batch dimension: (1, 224, 224, 3).
    """
    # Ensure RGB mode
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Resize to model input shape
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    
    # Convert to numpy array & normalize
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Expand to batch shape (1, 224, 224, 3)
    tensor = np.expand_dims(img_array, axis=0)
    return tensor


# ------------------------------------------------------------------------------
# 4. Request Schemas
# ------------------------------------------------------------------------------
class Base64PredictRequest(BaseModel):
    image: str  # Base64 data URL e.g. "data:image/jpeg;base64,..." or raw base64 string


# ------------------------------------------------------------------------------
# 5. API Endpoints
# ------------------------------------------------------------------------------
@app.get("/")
def health_check():
    """Health check endpoint required by project specifications."""
    model = get_model()
    return {
        "status": "Rythu Bazaar AI Backend Running",
        "model_loaded": model is not None,
        "classes_count": len(model_classes),
        "app": "Rythu Bazaar — AI Vegetable Recognition System"
    }


@app.get("/classes")
def list_classes():
    """Returns list of 15 detectable vegetables and detailed metadata."""
    result = []
    for cls in model_classes:
        meta = VEGETABLE_METADATA.get(cls, {
            "telugu": cls,
            "calories": "--",
            "nutrients": "--",
            "market_price": "--",
            "category": "Produce"
        })
        result.append({
            "class_name": cls,
            "display_name": cls.replace("_", " "),
            "telugu_name": meta["telugu"],
            "calories": meta["calories"],
            "nutrients": meta["nutrients"],
            "market_price": meta["market_price"],
            "category": meta["category"]
        })
    return {"classes": result, "total": len(result)}



@app.post("/register")
def register_user(user: UserRegister):
    conn = get_db_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")

    cursor = conn.cursor()
    hashed_pw = pwd_context.hash(user.password)

    try:
        query = "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)"
        cursor.execute(query, (user.username, user.email, hashed_pw))
        conn.commit()
        return {"message": "Registration successful! Please log in."}
    except Exception:
        raise HTTPException(status_code=400, detail="Username or Email already exists")
    finally:
        cursor.close()
        conn.close()

@app.post("/login")
def login_user(user: UserLogin):
    conn = get_db_connection()
    if not conn:
        raise HTTPException(status_code=500, detail="Database connection failed")

    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM users WHERE email = %s", (user.email,))
    db_user = cursor.fetchone()

    cursor.close()
    conn.close()

    if not db_user or not pwd_context.verify(user.password, db_user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    return {"message": "Login successful", "username": db_user["username"]}


@app.post("/predict")
async def predict_image(
    file: Optional[UploadFile] = File(None),
    payload: Optional[Base64PredictRequest] = Body(None)
):
    """
    Accepts an image frame from the web frontend, runs exact preprocessing
    (224x224, RGB, normalize) and CNN inference, and returns JSON:
    {"vegetable": "Bitter_Gourd", "confidence": 96.5}
    
    Supports both:
    1. multipart/form-data with file upload
    2. application/json with base64 image data URL
    """
    pil_image = None

    # Handle Multipart File Upload
    if file is not None:
        try:
            contents = await file.read()
            pil_image = Image.open(io.BytesIO(contents))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file upload: {str(e)}")

    # Handle Base64 JSON Payload
    elif payload is not None and payload.image:
        try:
            base64_str = payload.image
            if "," in base64_str:
                base64_str = base64_str.split(",")[1]
            image_data = base64.b64decode(base64_str)
            pil_image = Image.open(io.BytesIO(image_data))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {str(e)}")

    else:
        raise HTTPException(
            status_code=400,
            detail="No image provided. Please send either a multipart file or a base64 JSON payload."
        )

    # Preprocess image tensor
    tensor = preprocess_pil_image(pil_image)
    
    # Run Inference
    model = get_model()
    if model is None:
        # Fallback if model not trained yet
        return {
            "vegetable": "Model_Not_Trained",
            "confidence": 0.0,
            "display_name": "Model Not Trained",
            "telugu_name": "దయచేసి మోడల్ శిక్షణ పూర్తి చేయండి",
            "message": "Model weights not found. Please run 'python train_cnn.py' to train the model."
        }

    try:
        raw_predictions = model.predict(tensor, verbose=0)[0]
        best_index = int(np.argmax(raw_predictions))
        best_class = model_classes[best_index]
        confidence_val = float(raw_predictions[best_index]) * 100.0
        
        # Calculate Top 3 Predictions
        top_indices = np.argsort(raw_predictions)[::-1][:3]
        top3 = []
        for idx in top_indices:
            idx = int(idx)
            top3.append({
                "class": model_classes[idx],
                "display_name": model_classes[idx].replace("_", " "),
                "confidence": round(float(raw_predictions[idx]) * 100.0, 2)
            })

        metadata = VEGETABLE_METADATA.get(best_class, {})
        
        return {
            # Exact format required by specification:
            "vegetable": best_class,
            "confidence": round(confidence_val, 1),
            # Helpful enriched fields for the web UI:
            "display_name": best_class.replace("_", " "),
            "telugu_name": metadata.get("telugu", best_class),
            "nutrients": metadata.get("nutrients", "Fresh agricultural produce"),
            "calories": metadata.get("calories", "--"),
            "market_price": metadata.get("market_price", "--"),
            "top3": top3
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.post("/launch-opencv")
def launch_opencv_window():
    """
    Local trigger endpoint that runs opencv_live_cam.py for native cv2.imshow()
    desktop window testing.
    """
    opencv_script = os.path.join(AI_MODEL_DIR, "opencv_live_cam.py")
    if not os.path.exists(opencv_script):
        raise HTTPException(status_code=404, detail="opencv_live_cam.py script not found.")

    python_executable = sys.executable

    try:
        # Launch standalone OpenCV window in background process
        process = subprocess.Popen(
            [python_executable, opencv_script],
            cwd=AI_MODEL_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return {
            "status": "success",
            "pid": process.pid,
            "message": "Desktop OpenCV camera window launched! Check your taskbar for the window."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to launch OpenCV script: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    # Start FastAPI server on port 8000
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

