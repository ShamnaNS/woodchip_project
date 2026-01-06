# realtime_curve_detection.py
import cv2
import numpy as np
from ultralytics import YOLO
import time
import os

# ---------- USER SETTINGS ----------
MODEL_PATH = r"C:\Users\shamn\Downloads\woodchip_project\best.pt" 
CAM_INDEX = 0  # try 0,1,2 until your HD cam opens
CONFIDENCE = 0.25  # detection confidence threshold
MIN_CONTOUR_AREA = 500  # min pixels for a valid contour (adjust to your image size)
SHOW_DEBUG_WINDOWS = False  # set True to see intermediate windows (ROI, thresh, mask)


# Load model
model = YOLO(MODEL_PATH)

# Open the camera
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Cannot open camera. Try changing CAM_INDEX to 0 or 2.")
    exit()

print("Camera opened. Press 'q' to quit.")

def get_largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None
    return largest

def smooth_contour(contour, epsilon_factor=0.01):
    peri = cv2.arcLength(contour, True)
    eps = epsilon_factor * peri
    approx = cv2.approxPolyDP(contour, eps, True)
    return approx

def get_mask_from_contour(contour, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask

def compute_centroid_from_mask(mask):
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)

# Main loop
fps_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Run YOLO on the frame
    # results = model.predict(source=frame, conf=CONFIDENCE)  # alternative api
    results = model(frame, conf=CONFIDENCE)  # ultralytics v8 user-friendly
    r = results[0]

    # If no boxes, show frame and continue
    if r.boxes is None or len(r.boxes) == 0:
        # show FPS
        fps = 1.0 / (time.time() - fps_time + 1e-6)
        fps_time = time.time()
        cv2.putText(frame, f"FPS: {int(fps)}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
        cv2.imshow("Curve Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # Loop through boxes (x1,y1,x2,y2)
    boxes = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes, 'xyxy') else np.array(r.boxes.xyxy)
    scores = r.boxes.conf.cpu().numpy() if hasattr(r.boxes, 'conf') else np.array([b.conf for b in r.boxes])
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        # Safety check: clip coords
        x1, y1 = max(0,x1), max(0,y1)
        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            continue

        roi = frame[y1:y2, x1:x2].copy()
        # Preprocess: grayscale + blur
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)

        # Try Otsu threshold first
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Heuristic: if mask is mostly white background (mean high), invert
        if np.mean(thresh) > 127:
            thresh = cv2.bitwise_not(thresh)

        # Morphology to clean small holes/noise
        kernel = np.ones((5,5), np.uint8)
        clean = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel, iterations=1)

        # If empty, fallback to Canny edges + dilation
        if cv2.countNonZero(clean) < MIN_CONTOUR_AREA:
            edges = cv2.Canny(blur, 50, 150)
            edges = cv2.dilate(edges, kernel, iterations=1)
            mask_candidate = edges
        else:
            mask_candidate = clean

        # Find largest contour
        contour = get_largest_contour(mask_candidate)
        if contour is None:
            # nothing found; draw bounding box so you can see detection
            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
            continue

        # Smooth contour
        approx = smooth_contour(contour, epsilon_factor=0.01)

        # Build final mask filled
        filled_mask = get_mask_from_contour(approx, roi.shape)

        # Compute centroid in ROI coords
        centroid = compute_centroid_from_mask(filled_mask)
        if centroid is not None:
            cx_local, cy_local = centroid
            # convert to global coords on original frame
            cx_global = x1 + cx_local
            cy_global = y1 + cy_local
            # Draw centroid on main frame
            cv2.circle(frame, (cx_global, cy_global), 6, (0,0,255), -1)
            cv2.putText(frame, "Centroid", (cx_global+8, cy_global), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        # Draw contour on the main frame (shift contour coordinates by x1,y1)
        approx_global = approx.copy()
        approx_global[:,0,0] += x1
        approx_global[:,0,1] += y1
        cv2.drawContours(frame, [approx_global], -1, (0,255,0), 2)

        # Optionally draw the bounding box and score
        score = float(scores[i]) if len(scores) > i else 0.0
        cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
        cv2.putText(frame, f"woodchip {score:.2f}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)

        # Debug windows
        if SHOW_DEBUG_WINDOWS:
            cv2.imshow("ROI", roi)
            cv2.imshow("Thresh/Clean", clean)
            cv2.imshow("MaskCandidate", mask_candidate)
            cv2.imshow("FilledMask (ROI coords)", filled_mask)

    # FPS
    fps = 1.0 / (time.time() - fps_time + 1e-6)
    fps_time = time.time()
    cv2.putText(frame, f"FPS: {int(fps)}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Curve Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
