import os

images_dir = r"C:\Users\shamn\Downloads\woodchip_project\dataset\images\train"
labels_dir = r"C:\Users\shamn\Downloads\woodchip_project\dataset\labels\train"

image_exts = (".jpg", ".jpeg", ".png")

images = [
    f for f in os.listdir(images_dir)
    if f.lower().endswith(image_exts)
]

labels = [
    f for f in os.listdir(labels_dir)
    if f.lower().endswith(".txt")
]

missing = []

for img in images:
    label_name = os.path.splitext(img)[0] + ".txt"
    if label_name not in labels:
        missing.append(img)

print("===== CHECK RESULT =====")
print(f"Total images        : {len(images)}")
print(f"Total label files   : {len(labels)}")
print(f"Images missing label: {len(missing)}")

if missing:
    print("\nImages WITHOUT labels:")
    for m in missing:
        print(" ", m)
else:
    print("\n✅ Every image has a corresponding label file!")

