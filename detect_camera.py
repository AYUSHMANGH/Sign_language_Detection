import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Open the default camera (0) using DirectShow on Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Could not open camera 0")

cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("YOLO Detection", cv2.WND_PROP_TOPMOST, 1)

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Run YOLO inference on the frame (lower conf for live webcam lighting/motion)
        results = model(frame, device="cpu", conf=0.50, iou=0.45, imgsz=640, verbose=False)

        # Draw bounding boxes and labels on the frame
        annotated_frame = results[0].plot()
        boxes = results[0].boxes
        status = (
            f"Detections: {len(boxes)} (max conf: {float(boxes.conf.max()):.2f})"
            if len(boxes) > 0
            else "Detections: 0"
        )
        cv2.putText(
            annotated_frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        # Display the annotated frame
        cv2.imshow("YOLO Detection", annotated_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
