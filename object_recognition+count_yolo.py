import cv2
from collections import Counter
from ultralytics import YOLO

def main():
    # Load lightweight Nano model for real-time CPU performance
    model = YOLO("yolov8s.pt")
    
    # External USB camera (index 1 on Windows 11 with DirectShow backend)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Webcam index 1 unavailable. Falling back to index 0...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: No functional webcam found.")
            return

    # Track unique object IDs cumulatively across video frames
    seen_ids = set()

    print("Starting Object Detection & Counting. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam.")
            break

        # Run multi-object tracking to assign persistent IDs across frames
        results = model.track(frame, persist=True, conf=0.35, verbose=False)
        annotated_frame = results[0].plot()

        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            class_ids = boxes.cls.cpu().numpy().astype(int)
            class_counts = Counter([model.names[c] for c in class_ids])

            # Accumulate persistent IDs for unique total counting
            if boxes.id is not None:
                track_ids = boxes.id.cpu().numpy().astype(int)
                seen_ids.update(track_ids)

            # Draw semi-transparent background panel for text overlay readability
            overlay = annotated_frame.copy()
            panel_height = 45 + (len(class_counts) * 22)
            cv2.rectangle(overlay, (10, 10), (320, panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.65, annotated_frame, 0.35, 0, annotated_frame)

            # Header: Live count in frame vs cumulative unique count
            cv2.putText(annotated_frame, f"Frame Total: {len(boxes)} | Total Unique: {len(seen_ids)}", 
                        (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Itemized breakdown per detected object category
            y_offset = 55
            for obj_name, count in class_counts.items():
                cv2.putText(annotated_frame, f"- {obj_name}: {count}", 
                            (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 22

        cv2.imshow("YOLO Real-Time Object Detection & Counting", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
