# 🌾 Rythu Bazaar — AI Produce Recognition & Smart Market Platform

> **Empowering Local Farmers' Markets with Computer Vision & Full-Stack Engineering**  
> **Live Demo:** [https://rythu-bazaarai.vercel.app/](https://rythu-bazaarai.vercel.app/)

An end-to-end computer vision and full-stack web application for real-time vegetable recognition using **MobileNetV2 Transfer Learning (TensorFlow/Keras)**, **OpenCV**, a **Python FastAPI** backend, and a **dual-database architecture (MySQL + Supabase)**.

---

## 📸 Application Preview

### 1. Authentication & Animated Produce UI (`index.html`)
![Rythu Bazaar Login Screen](screenshots/Login.png)

### 2. Live AI Produce Scanner & Recognition Output (`dashboard.html`)
![Live AI Scanner Dashboard](screenshots/dashboard-scanner.png)

### 3. 15-Class Produce Reference Gallery
![15 Detectable Vegetable Classes](screenshots/vegetables-classes.png)

---

## 📋 Table of Contents
1. [Project Overview](#-project-overview)
2. [Current Scope & Active Modules](#-current-scope--active-modules)
3. [15 Detectable Vegetable Classes](#-15-detectable-vegetable-classes)
4. [System & Computer Vision Architecture](#-system--computer-vision-architecture)
5. [Folder Structure](#-folder-structure)
6. [Quickstart Guide (Local Setup)](#-quickstart-guide-local-setup)
7. [API Documentation](#-api-documentation)
8. [Deployment & Database Architecture](#-deployment--database-architecture)

---

## 🌟 Project Overview

**Rythu Bazaar** (రైతు బజార్ — *Farmer's Market*) assists farmers, market vendors, and consumers in identifying fresh agricultural produce in real time alongside bilingual English/Telugu names, nutritional insights, and estimated market pricing.

### Key Engineering Highlights
- **Deep Learning Vision Model (`MobileNetV2`):** Fine-tuned transfer learning classifier trained on **15 Indian market vegetable classes** at `224×224×3` RGB input resolution.
- **Dual Inference Engine:**
  1. **Web Browser Scanner:** Captures webcam frames via HTML5 `navigator.mediaDevices.getUserMedia()` every 500ms or processes uploaded produce photos.
  2. **Desktop OpenCV Pipeline:** Standalone native camera inference (`cv2.VideoCapture(0)`) with live HUD reticles (`opencv_live_cam.py`).
- **Dual-Database & Cloud Fallback Design:**
  - **Local Development:** FastAPI backend connected to **MySQL Workbench** with `bcrypt` password hashing, automated schema initialization (`init_db()`), and `.env` credential management.
  - **Live Cloud Deployment (Vercel):** Integrated **Supabase (PostgreSQL)** authentication and automatic **Cloud Demo Mode** so visitors can test authentication, photo uploads, and sample inference online without a local GPU/API server.
- **Accessibility & Localization:** Bilingual English + Telugu produce labels (`టమాట`, `వంకాయ`, etc.) and hands-free **Web Speech API** voice announcements.

---

## ✅ Current Scope & Active Modules

To ensure transparency for reviewers and contributors, here is the current implementation status of the dashboard:

| Module / UI Section | Status | Functionality |
| :--- | :--- | :--- |
| **User Authentication (`index.html`)** | **Active** | Sign-up and login powered by **Supabase Auth** (cloud) and **FastAPI + MySQL** (local). |
| **Live Web Cam Scanner** | **Active** | Real-time browser camera streaming with 500ms frame inference and confidence HUD. |
| **Upload Photo Recognition** | **Active** | Upload any produce image for instant classification, confidence bar, nutrition & price cards. |
| **15-Class Sample Gallery & Search** | **Active** | Clickable reference cards and search bar for instant demo inference across all 15 vegetables. |
| **Desktop OpenCV Launcher** | **Active (Local)** | Launches native `cv2.imshow()` desktop window when running FastAPI locally. |
| **Marketplace Navigation & Sidebar Categories** | **UI Roadmap** | Top navigation links (`Home`, `About Us`, `Shop`, `Rythu Bazaars`, `FAQ's`), Wishlist/Cart counters, and secondary sidebar categories (`Fruits`, `Leafy Green`, `Flowers`, `Groceries`) are frontend UI placeholders planned for future e-commerce expansion. |

---

## 🥦 15 Detectable Vegetable Classes

| # | Class Label | Telugu Name (తెలుగు) | Category |
|---|-------------|----------------------|----------|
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

## 🧠 System & Computer Vision Architecture

```text
[Webcam Stream / Uploaded Photo]
               │
               ▼
┌─────────────────────────────────────────┐
│        1. Image Preprocessing           │
│ • Resize frame to 224 × 224 pixels      │
│ • Color space conversion: BGR ➔ RGB     │
│ • Pixel normalization: [0.0, 1.0]       │
└─────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│       2. MobileNetV2 CNN Classifier     │
│ • Input Tensor: (1, 224, 224, 3)        │
│ • Frozen ImageNet Feature Extractor     │
│ • GlobalAveragePooling2D                │
│ • Dense(256, ReLU) + Dropout(0.3)       │
│ • Dense(15, Softmax) Output Layer       │
└─────────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│        3. Prediction & Persistence      │
│ • Argmax Class + Top-3 Probabilities    │
│ • Bilingual Metadata & Speech Output    │
│ • Auth & Records: MySQL / Supabase      │
└─────────────────────────────────────────┘
