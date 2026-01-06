import cv2
import os

# ---------- Settings ----------
camera_index = 1   # Force external HD cam (change if needed)
output_folder = "woodchip_images"
os.makedirs(output_folder, exist_ok=True)

# ---------- Connect to camera ----------
cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print(f"❌ Could not open camera at index {camera_index}.")
    print("👉 Try changing camera_index to 0, 2, etc.")
    exit()
else:
    print(f"✅ Connected to camera at index {camera_index}.")

# Try forcing HD resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------- Capture loop ----------
count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame. Closing...")
        break

    cv2.imshow("Woodchip Capture - Press SPACE to save, ESC to exit", frame)

    key = cv2.waitKey(1)
    if key % 256 == 27:  # ESC to exit
        print("👋 Escape pressed, closing...")
        break
    elif key % 256 == 32:  # SPACE to capture
        img_name = os.path.join(output_folder, f"woodchip_{count}.jpg")
        cv2.imwrite(img_name, frame)
        print(f"💾 Saved: {img_name}")
        count += 1

cap.release()
cv2.destroyAllWindows()
