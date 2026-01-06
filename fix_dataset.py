import os

# Your folders
image_folder = r"C:\Users\shamn\Downloads\woodchip_images"
label_folder = r"C:\Users\shamn\Downloads\annotations"

# Get lists
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
label_files = [f for f in os.listdir(label_folder) if f.lower().endswith('.txt')]

image_stems = set(os.path.splitext(f)[0] for f in image_files)
label_stems = set(os.path.splitext(f)[0] for f in label_files)

print(f"Found {len(image_files)} images and {len(label_files)} labels")

# 1. Delete labels with no matching image
for lbl in label_files:
    stem = os.path.splitext(lbl)[0]
    if stem not in image_stems:
        os.remove(os.path.join(label_folder, lbl))
        print(f"❌ Deleted orphan label: {lbl}")

# 2. Create empty labels for images with no label
for img in image_files:
    stem = os.path.splitext(img)[0]
    label_path = os.path.join(label_folder, stem + ".txt")
    if not os.path.exists(label_path):
        with open(label_path, "w") as f:
            pass
        print(f"✅ Created empty label for: {img}")

print("✨ Dataset fixed! Every image has exactly one label now.")
