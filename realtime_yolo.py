import cv2
from ultralytics import YOLO

# Load your trained model (change path if needed)
model = YOLO(r"C:\Users\shamn\Downloads\best.pt")

# Open webcam (0 = default laptop camera, change to 1 if external cam)
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run YOLO detection
    results = model.predict(frame, conf=0.5, verbose=False)
    
    # Plot results
    annotated_frame = results[0].plot()
    
    cv2.imshow("YOLO Real-Time Detection", annotated_frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
