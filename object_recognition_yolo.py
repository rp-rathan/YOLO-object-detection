import cv2
from ultralytics import YOLO

def main():
    # Load lightweight Nano model optimized for CPU real-time detection
    # Automatically downloads 'yolov8n.pt' on first run (detects all 80 COCO classes)
    model = YOLO("yolov8s.pt")

    # Index 1 targets an external USB camera on Windows 11 (CAP_DSHOW avoids video lag)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    # 640x480 resolution balances visual clarity and high FPS on CPU
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open USB webcam at index 1. Trying default camera index 0...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: No webcam found.")
            return

    print("Starting Object & Vehicle Detection. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam.")
            break

        # Run inference across all 80 classes (stream=True optimizes memory usage)
        results = model(frame, stream=True, conf=0.40)

        # Plot bounding boxes, class names, and confidence scores onto frame
        for r in results:
            annotated_frame = r.plot()

        cv2.imshow("YOLO Real-Time Object & Vehicle Detection", annotated_frame)

        # Press 'q' to exit the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()