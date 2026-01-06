from ultralytics import YOLO
import cv2

# ===============================
# CHANGE THESE IF NEEDED
# ===============================
MODEL_PATH = "best.pt"
CAMERA_INDEX = 1        # change to 0 or 2 if needed
WIDTH = 1280            # HD width
HEIGHT = 720            # HD height
CONFIDENCE = 0.5

# Load YOLO model
model = YOLO(MODEL_PATH)

# Open webcam
cap = cv2.VideoCapture(CAMERA_INDEX)

# Force HD resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📷 Camera resolution: {actual_w} x {actual_h}")

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # YOLO inference
    results = model(frame, conf=CONFIDENCE, verbose=False)

    # Draw detections
    annotated_frame = results[0].plot()

    cv2.imshow("Real-time Woodchip Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
