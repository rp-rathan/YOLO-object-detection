#A lightweight computer vision application built with Ultralytics YOLOv8 and OpenCV. Designed for **Windows 11** running on **CPU environments**, this project provides real-time detection, live occupancy counting, and persistent tracking for objects, vehicles, humans, and animals via an external USB webcam.

---

## Features

* **Multi-Category Scripts:**
  * **General & Vehicle Detection:** Detects COCO dataset categories (cars, trucks, buses, motorcycles, laptops, phones, etc.) in real-time.
  * **Human & Animal Tracking:** Filters detection specifically to humans and animals (dogs, cats, birds, cows, etc.) to minimize unnecessary processing.
  * **Live & Unique Counting:** Uses `ByteTrack` to count current occupancy per frame alongside total cumulative unique visitors/objects.
* **CPU-Optimized Setup:** Specifically configured with `cv2.CAP_DSHOW` and a 640x480 resolution to maintain smooth frame rates without dedicated GPU hardware.

---

## Why YOLOv8 Small (`yolov8s.pt`)?

This project uses the **YOLOv8 Small (`yolov8s.pt`)** model weights instead of Nano (`yolov8n.pt`) or larger variants:

* **CPU Performance Balance:** `yolov8s` delivers higher detection accuracy (mAP) for small or overlapping objects while keeping processing light enough to run on a standard CPU.
* **Accuracy over Nano:** Provides significantly fewer false positives for human and animal body postures compared to lower-tier models.

---

## Prerequisites

* **Operating System:** Windows 11
* **Hardware:** Intel i7 CPU, External USB RGB camera
* **Software:** Python 3.8+, VS Code

---

## Installation

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/your-username/yolo-webcam-object-detection.git](https://github.com/your-username/yolo-webcam-object-detection.git)
   cd yolo-webcam-object-detection
