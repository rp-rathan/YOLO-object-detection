# Real-Time Object & Vehicle Detection using YOLOv8 & OpenCV

A lightweight, real-time computer vision application using Ultralytics YOLOv8 and OpenCV to detect vehicles, people, pets, and everyday objects directly from an external USB webcam.

Optimized for **Windows 11** and tuned to run smoothly on **CPU** without requiring a dedicated GPU.

---

## Features
* **All-Class Detection:** Detects all 80 COCO dataset classes (cars, trucks, buses, motorcycles, bicycles, people, animals, electronics, etc.).
* **Real-Time Webcam Feed:** Configured specifically for external USB cameras on Windows using OpenCV DirectShow (`cv2.CAP_DSHOW`).
* **CPU Optimized:** Uses lightweight Nano model weights (`yolov8n.pt`) at 640x480 resolution for high FPS on standard hardware.

---

## Prerequisites
* Windows 11
* Python 3.8+
* USB Webcam plugged into your system

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/yolo-webcam-object-detection.git](https://github.com/your-username/yolo-webcam-object-detection.git)
   cd yolo-webcam-object-detection
