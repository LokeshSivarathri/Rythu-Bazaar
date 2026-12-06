# 🌾 Rythu Bazaar — AI-Powered Vegetable Recognition & Digital Marketplace

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-CNN-orange?logo=tensorflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/Database-Supabase%20PostgreSQL-3ECF8E?logo=supabase&logoColor=white)
![Vercel](https://img.shields.io/badge/Deployment-Vercel-black?logo=vercel&logoColor=white)

**Rythu Bazaar** is a full-stack smart agriculture and digital marketplace platform that bridges local farmers and consumers. By combining a **Convolutional Neural Network (CNN) & OpenCV computer vision pipeline** for automated vegetable classification with a **relational SQL database backend**, the platform eliminates manual produce cataloging and delivers real-time pricing, inventory management, and instant AI produce scanning.

---

## 📸 Application Preview

| Farmer & User Authentication | AI Vegetable Scanner Dashboard | Supported Produce Classes |
| :---: | :---: | :---: |
| ![Login Screen](screenshots/Login.png) | ![Dashboard Scanner](screenshots/dashboard-scanner.png) | ![Vegetable Classes](screenshots/vegetables-classes.png) |

---

## 🚀 Key Features

* **Real-Time AI Produce Recognition:** Upload images or use a live OpenCV camera feed (`opencv_live_cam.py`) to classify vegetables using a trained CNN model (`vegetable_cnn_model.h5`).
* **SQL-Backed Inventory & Pricing:** Dynamically links AI predictions to live database records—retrieving market prices, stock availability, and farmer listings in real time.
* **Interactive Analytics & Marketplace Dashboard:** Responsive web dashboard (`dashboard.html`) displaying scan history, produce classes, and live catalog updates.
* **Cloud-Native Architecture:** Configured for seamless deployment on **Vercel** (`vercel.json`) with managed **Supabase PostgreSQL** storage.

---

## 👨‍💻 My Role & Key Contributions

I architected and implemented the **SQL Database & Backend Integration layer**, ensuring reliable, low-latency communication between the frontend, AI inference service, and cloud database:

1. **Database Architecture & Connection Management (`backend/database.py`):**
   * Configured secure environment-driven connections between the Python backend and the **Supabase PostgreSQL** relational database.
   * Designed structured SQL tables and relationships to manage user accounts, produce inventory, daily market rates, and AI scan logs.
2. **Backend API Development (`backend/main.py`):**
   * Built RESTful API endpoints handling data ingestion, produce queries, and real-time CRUD operations.
   * Connected the CNN prediction pipeline with SQL lookups so that every classified vegetable automatically fetches its corresponding price and stock metadata from the database.
3. **End-to-End Integration & Deployment (`supabase-config.js`, `vercel.json`):**
   * Synchronized client-side authentication and database queries with backend endpoints for consistent state management across the dashboard.

---

## 🏗️ System Architecture

```text
┌─────────────────────────────┐
│   Frontend (HTML/CSS/JS)    │
│  index.html / dashboard.html│
└──────────────┬──────────────┘
               │ REST API / Auth
               ▼
┌─────────────────────────────┐       ┌─────────────────────────────────┐
│   Python Backend Server     │◄─────►│   AI & Computer Vision Module   │
│      backend/main.py        │       │ train_cnn.py / opencv_live_cam  │
└──────────────┬──────────────┘       └─────────────────────────────────┘
               │ SQL Queries (backend/database.py)
               ▼
┌─────────────────────────────┐
│ Supabase PostgreSQL Database│
│ (Produce, Pricing, Logs)    │
└─────────────────────────────┘