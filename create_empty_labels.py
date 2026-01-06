import cv2
import os

# ---------- Settings ----------
camera_index = 1   # Try 1 for external HD webcam

output_folder = r"C:\Users\shamn\Downloads\woodchip_project\dataset\images\train"
os.makedirs(output_folder, exist_ok=True)

# ---------- Connect to camera ----------
cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print(f"❌ Could not open camera at index {camera_index}.")
    print("👉 Try changing camera_index to 0, 2, etc.")
    exit()
else:
    print(f"✅ Connected to camera at index {camera_index}.")

# Try forcing resolution (change to 1280x720 if supported)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📷 Camera resolution: {actual_w} x {actual_h}")

# ---------- Capture loop ----------
count = len([
    f for f in os.listdir(output_folder)
    if f.endswith(".jpg")
])

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame. Closing...")
        break

    cv2.imshow("Capture - SPACE to save | ESC to exit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        print("👋 Escape pressed, closing...")
        break
    elif key == 32:  # SPACE
        img_name = os.path.join(output_folder, f"human_{count:04d}.jpg")
        cv2.imwrite(img_name, frame)
        print(f"💾 Saved: {img_name}")
        count += 1

cap.release()
cv2.destroyAllWindows()
