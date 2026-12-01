# 🌾 Rythu Bazaar — AI Vegetable Recognition Web Application

> **Empowering Local Farmers' Markets with Computer Vision & Deep Learning**  
> An end-to-end, beginner-friendly web application for real-time vegetable recognition using **MobileNetV2 Transfer Learning**, **OpenCV**, and a **FastAPI** backend with a modern **HTML5 / CSS3 / Vanilla JS** market UI.

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [15 Detectable Vegetable Classes](#-15-detectable-vegetable-classes)
3. [Folder Structure](#-folder-structure)
4. [Computer Vision Pipeline Architecture](#-computer-vision-pipeline-architecture)
5. [Quickstart Step-by-Step Guide](#-quickstart-step-by-step-guide)
   - [Step 1: Environment Setup](#step-1-environment-setup)
   - [Step 2: Train the CNN Model](#step-2-train-the-cnn-model)
   - [Step 3: Run the Standalone OpenCV Camera](#step-3-run-the-standalone-opencv-camera)
   - [Step 4: Start the FastAPI Backend](#step-4-start-the-fastapi-backend)
   - [Step 5: Launch the Frontend Web Application](#step-5-launch-the-frontend-web-application)
6. [API Documentation](#-api-documentation)
7. [Frontend UI Features & Vercel Deployment](#-frontend-ui-features--vercel-deployment)
8. [Future Supabase Authentication & Database Integration](#-future-supabase-authentication--database-integration)
9. [Key Concepts for Students](#-key-concepts-for-students)

---

## 🌟 Project Overview

**Rythu Bazaar** (రైతు బజార్ — *Farmer's Market*) is an AI-powered vegetable identification platform designed to assist farmers, market vendors, and consumers in instantly recognizing fresh agricultural produce.

### Core Highlights:
- **High-Accuracy CNN**: Powered by **MobileNetV2 Transfer Learning**, fine-tuned on **15 vegetable categories** with input dimensions of `224×224×3` RGB.
- **Dual Inference Mode**:
  1. **Web Browser Scanner**: Stream webcam directly through HTML5 `navigator.mediaDevices.getUserMedia`, capturing frames every 500ms and calling the FastAPI backend.
  2. **Desktop OpenCV Camera**: Native high-speed OpenCV feed (`cv2.VideoCapture(0)`) with real-time HUD and `cv2.imshow()`.
- **Clean Digirythu-Inspired UI**: Agricultural green (`#198754` / `#28A745`) and pure white theme with real-time HUD overlays, Telugu produce names, calorie details, and voice announcements via Web Speech API.
- **Zero Complex Build Steps**: Pure HTML, CSS, and Vanilla JS, 100% ready for deployment on **Vercel**.

---

## 🥦 15 Detectable Vegetable Classes

The neural network is trained on the 15 standard vegetable varieties found in regional Indian Rythu Bazaars:

| # | Vegetable Class | Telugu Name (తెలుగు) | Market Category |
|---|----------------|----------------------|-----------------|
| 1 | `Bean` | చిక్కుడుకాయ (Chikkudukaya) | Legumes |
| 2 | `Bitter_Gourd` | కాకరకాయ (Kakarakaya) | Gourds |
| 3 | `Bottle_Gourd` | సొరకాయ (Sorakaya) | Gourds |
| 4 | `Brinjal` | వంకాయ (Vankaya) | Nightshades |
| 5 | `Broccoli` | బ్రోకలీ (Broccoli) | Cruciferous |
| 6 | `Cabbage` | క్యాబేజీ (Cabbage) | Cruciferous |
| 7 | `Capsicum` | బెంగళూరు మిరప (Capsicum) | Nightshades |
| 8 | `Carrot` | క్యారెట్ (Carrot) | Root Vegetables |
| 9 | `Cauliflower` | కాలీఫ్లవర్ (Cauliflower) | Cruciferous |
| 10 | `Cucumber` | దోసకాయ (Dosakaya) | Cucurbits |
| 11 | `Papaya` | బొప్పాయి (Boppayi) | Fruits / Produce |
| 12 | `Potato` | బంగాళాదుంప (Bangaladumpa) | Tubers |
| 13 | `Pumpkin` | గుమ్మడికాయ (Gummadikaya) | Cucurbits |
| 14 | `Radish` | ముల్లంగి (Mullangi) | Root Vegetables |
| 15 | `Tomato` | టమాట (Tomato) | Nightshades |

---

## 📁 Folder Structure

```text
Rythu Bazaar/
├── frontend/                  # Deploy this folder directly to Vercel
│   ├── index.html             # Main Rythu Bazaar UI (Top navbar, sidebar, camera viewport)
│   ├── style.css              # Agricultural green-and-white responsive market theme
│   ├── script.js              # Live cam streamer, 500ms API inference, HUD rendering
│   └── supabase-config.js     # Empty template ready for future Supabase credentials
├── backend/                   # Python FastAPI server
│   ├── main.py                # REST API routes (/predict, /launch-opencv, /classes)
│   └── requirements.txt       # fastapi, uvicorn, tensorflow, opencv-python, pillow, numpy
├── ai_model/                  # CNN Training & Standalone OpenCV script
│   ├── train_cnn.py           # Trains MobileNetV2 CNN on the 15 vegetable classes (224x224)
│   ├── opencv_live_cam.py     # Standalone cv2.VideoCapture(0) + cv2.imshow() loop with HUD
│   ├── vegetable_cnn_model.h5 # Trained Keras CNN model weights
│   └── class_indices.json     # Class name to integer index mapping
├── dataset/                   # Dataset junction/folder
│   └── Vegetable Images/      # train / validation / test folders (15 classes each)
├── vercel.json                # Pre-configured Vercel routing configuration
└── README.md                  # Complete documentation and student guide
```

---

## 🧠 Computer Vision Pipeline Architecture

```
[Webcam / Video Frame / Photo]
            │
            ▼
┌───────────────────────────────────────┐
│       1. Frame Preprocessing          │
│ • Resize image to 224 x 224 pixels    │
│ • Convert color space: BGR ➔ RGB      │
│ • Normalize pixel values: [0.0, 1.0]   │
└───────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│       2. MobileNetV2 CNN Model        │
│ • Input Shape: (1, 224, 224, 3)       │
│ • ImageNet Frozen Convolution Base    │
│ • GlobalAveragePooling2D              │
│ • Dense(256, ReLU) + Dropout(0.3)     │
│ • Dense(15, Softmax) Output Layer     │
└───────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────┐
│       3. Prediction Output            │
│ • Class Index: argmax(predictions)    │
│ • Confidence: max(predictions) * 100% │
│ • Telugu Name & Nutritional Info      │
└───────────────────────────────────────┘
            │
      ┌─────┴────────────────┐
      ▼                      ▼
[OpenCV Window HUD]    [FastAPI JSON Response]
(cv2.putText + Reticle) (Webcam Overlay & Audio)
```

---

## 🚀 Quickstart Step-by-Step Guide

### Step 1: Environment Setup

Ensure you have **Python 3.10 or 3.11** installed.

Open PowerShell or Terminal in the project root:
```bash
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install backend dependencies
pip install -r backend/requirements.txt
```

---

### Step 2: Train the CNN Model

Run the training script inside `ai_model/`:

```bash
# Standard 4-epoch training on the 15 vegetable classes:
python ai_model/train_cnn.py

# Or quick testing mode (2 epochs on a small subset):
python ai_model/train_cnn.py --quick
```

**What this produces:**
- `ai_model/vegetable_cnn_model.h5`: The saved weights of the trained neural network.
- `ai_model/class_indices.json`: JSON dictionary mapping class indices `0..14` to vegetable names.

---

### Step 3: Run the Standalone OpenCV Camera

To test native OpenCV desktop video capture with real-time bounding box and HUD overlays:

```bash
python ai_model/opencv_live_cam.py
```

- **Controls**:
  - Point your laptop or USB webcam at a vegetable.
  - Look at the green scanning reticle and confidence indicator.
  - Press **`q`** or **`ESC`** on the keyboard to exit the OpenCV window.

---

### Step 4: Start the FastAPI Backend

Start the REST API server to serve predictions to the web frontend:

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will start at:
- **Base URL**: `http://localhost:8000`
- **Interactive Swagger Docs**: `http://localhost:8000/docs`

---

### Step 5: Launch the Frontend Web Application

Open `frontend/index.html` in your web browser:
- **Option A (VS Code Live Server)**: Right-click `frontend/index.html` and select **"Open with Live Server"**.
- **Option B (Python HTTP Server)**:
  ```bash
  cd frontend
  python -m http.server 3000
  ```
  Open `http://localhost:3000` in your browser.
- **Option C**: Double-click `frontend/index.html` to open directly in Chrome/Edge.

---

## 📡 API Documentation

### 1. Health Check
- **`GET /`**
- **Response**:
  ```json
  {
    "status": "Rythu Bazaar AI Backend Running",
    "model_loaded": true,
    "classes_count": 15,
    "app": "Rythu Bazaar — AI Vegetable Recognition System"
  }
  ```

### 2. Predict Vegetable
- **`POST /predict`**
- **Input**: Multipart `file` (image upload) OR JSON payload `{"image": "data:image/jpeg;base64,..."}`.
- **Response**:
  ```json
  {
    "vegetable": "Bitter_Gourd",
    "confidence": 96.5,
    "display_name": "Bitter Gourd",
    "telugu_name": "కాకరకాయ (Kakarakaya)",
    "nutrients": "Charantin, Vitamin C, Folate",
    "calories": "17 kcal / 100g",
    "market_price": "₹35 - ₹50 / kg",
    "top3": [
      { "class": "Bitter_Gourd", "display_name": "Bitter Gourd", "confidence": 96.5 },
      { "class": "Cucumber", "display_name": "Cucumber", "confidence": 2.1 },
      { "class": "Bottle_Gourd", "display_name": "Bottle Gourd", "confidence": 0.8 }
    ]
  }
  ```

### 3. Launch Desktop OpenCV Window
- **`POST /launch-opencv`**
- **Response**:
  ```json
  {
    "status": "success",
    "pid": 14208,
    "message": "Desktop OpenCV camera window launched! Check your taskbar for the window."
  }
  ```

---

## 🎨 Frontend UI Features & Vercel Deployment

### Design Highlights:
- **Top Bar**: Rythu Bazaar logo, navigation links (`Home`, `About Us`, `Shop` with active underline, `Rythu Bazaars`, `FAQ's`), search bar, wishlist/cart count (`0`), and backend connectivity pill.
- **Strict Constraint Adherence**: **No Login or Register buttons** are included.
- **Left Sidebar**:
  - Dark Green Header Card: **"Farming Types"**.
  - Inactive Placeholder buttons (`Vegetables`, `Fruits`, `Leafy Green`, `Flowers`, `Groceries`) with friendly toast notification: `"Coming soon in next update!"`.
  - 6th Button: **`Live Cam`** (camera icon with active pulsing indicator) activates the camera scanner.
- **Interactive Camera Box**:
  - **Start Live Cam** & **Stop Cam** buttons.
  - Video stream sends frames to `/predict` every 500ms.
  - Live HUD reticle with scanning laser animation and floating detection pill.
  - **"Open Desktop OpenCV Window"** button calls `/launch-opencv`.
- **Demo Gallery**: Clickable chips for all 15 classes for immediate testing without holding a physical vegetable.
- **Voice Announcements**: Optional Web Speech API synthesis pronouncing the recognized vegetable name.

### Deploying to Vercel:
1. Push your repository to GitHub.
2. In [Vercel Dashboard](https://vercel.com), click **Add New Project** and select this repository.
3. Set the **Root Directory** to `./` (or `./frontend`).
4. Click **Deploy**. Vercel will automatically read `vercel.json` and serve the responsive frontend globally!

---

## 🔐 Future Supabase Authentication & Database Integration

The file `frontend/supabase-config.js` is pre-configured as a clean template. When you are ready to add User Accounts, Cart Persistence, or Cloud Storage:
1. Create a free project at [supabase.com](https://supabase.com).
2. Insert your `SUPABASE_URL` and `SUPABASE_ANON_KEY` in `frontend/supabase-config.js`.
3. Include the Supabase CDN script in `frontend/index.html`:
   ```html
   <script src="https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2"></script>
   ```

---

## 🎓 Key Concepts for Students

1. **Why `224x224` resolution?**  
   Standard pre-trained vision backbones like MobileNetV2 and ResNet are optimized for 224x224 input tensors, giving the best trade-off between spatial detail and CPU inference latency.
2. **Why convert BGR to RGB?**  
   OpenCV natively loads and captures frames in **BGR** (Blue-Green-Red) format, whereas Keras/TensorFlow and HTML5 canvas use **RGB**. Converting via `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` ensures proper color channels.
3. **What is Softmax?**  
   The final layer applies `exp(z_i) / sum(exp(z))`, transforming raw neural network logits into a probability distribution that sums to `1.0` (or `100%`).
4. **Why 500ms intervals on the web?**  
   Streaming 30 frames per second over HTTP can saturate network bandwidth and cause server latency. Sampling 1 frame every 500ms provides smooth real-time feedback with minimal resource usage.

---

*Developed for Rythu Bazaar — Agricultural Intelligence Project.*

