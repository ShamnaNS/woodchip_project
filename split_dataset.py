import os
import random
import shutil

# Paths
image_folder = r"C:\Users\shamn\Downloads\woodchip_images"
label_folder = r"C:\Users\shamn\Downloads\annotations"

train_image_folder = r"C:\Users\shamn\Downloads\dataset\images\train"
val_image_folder = r"C:\Users\shamn\Downloads\dataset\images\val"
train_label_folder = r"C:\Users\shamn\Downloads\dataset\labels\train"
val_label_folder = r"C:\Users\shamn\Downloads\dataset\labels\val"

# Parameters
split_ratio = 0.8  # 80% train, 20% val

# Collect all images
image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
random.shuffle(image_files)

# Split
split_index = int(len(image_files) * split_ratio)
train_files = image_files[:split_index]
val_files = image_files[split_index:]

def move_files(file_list, dest_img_folder, dest_lbl_folder):
    for img_file in file_list:
        img_stem, _ = os.path.splitext(img_file)
        label_file = img_stem + ".txt"

        src_img = os.path.join(image_folder, img_file)
        src_lbl = os.path.join(label_folder, label_file)

        dst_img = os.path.join(dest_img_folder, img_file)
        dst_lbl = os.path.join(dest_lbl_folder, label_file)

        # Copy image
        shutil.copy2(src_img, dst_img)

        # Copy label (make empty if missing)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl)
        else:
            with open(dst_lbl, "w") as f:
                pass

        print(f"✅ Moved {img_file} and {label_file}")

# Move train and val
move_files(train_files, train_image_folder, train_label_folder)
move_files(val_files, val_image_folder, val_label_folder)

print(f"✨ Done! {len(train_files)} training and {len(val_files)} validation images.")
