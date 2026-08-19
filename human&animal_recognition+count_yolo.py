import cv2
from collections import Counter
from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")
    
    # Target COCO class IDs for humans and animals:
    # 0: person
    # 14: bird, 15: cat, 16: dog, 17: horse, 18: sheep, 19: cow, 
    # 20: elephant, 21: bear, 22: zebra, 23: giraffe
    HUMANS_AND_ANIMALS = [0, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: No functional webcam found.")
            return

    seen_ids = set()

    print("Detecting humans and animals only. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Filter detections specifically to human and animal class IDs
        results = model.track(
            frame, 
            persist=True, 
            classes=HUMANS_AND_ANIMALS, 
            conf=0.35, 
            verbose=False
        )
        
        annotated_frame = results[0].plot()
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            class_ids = boxes.cls.cpu().numpy().astype(int)
            class_counts = Counter([model.names[c] for c in class_ids])

            if boxes.id is not None:
                track_ids = boxes.id.cpu().numpy().astype(int)
                seen_ids.update(track_ids)

            # Draw semi-transparent background panel
            overlay = annotated_frame.copy()
            panel_height = 45 + (len(class_counts) * 22)
            cv2.rectangle(overlay, (10, 10), (320, panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.65, annotated_frame, 0.35, 0, annotated_frame)

            # Draw counts on screen
            cv2.putText(annotated_frame, f"Frame Total: {len(boxes)} | Total Unique: {len(seen_ids)}", 
                        (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            y_offset = 55
            for obj_name, count in class_counts.items():
                cv2.putText(annotated_frame, f"- {obj_name}: {count}", 
                            (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 22

        cv2.imshow("Human & Animal Detection + Counting", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
