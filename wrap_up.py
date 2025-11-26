from IPython import get_ipython
from IPython.display import display
from roboflow import Roboflow

rf = Roboflow(api_key="2tK7IMr5mquRtlzLwPKB")
project = rf.workspace("praktikwudhu").project("praktik_wudhu_2")
version = project.version(3)
dataset = version.download("yolov8")

import cv2
import os
import albumentations as A
from tqdm import tqdm
import shutil
import random
from collections import defaultdict

# Ubah path ini sesuai hasil ekstrak dari Roboflow
src_images = "Praktik_Wudhu_2-3/train/images"
src_labels = "Praktik_Wudhu_2-3/train/labels"
dst_base = "dataset_final"

# Membuat struktur folder tujuan
for split in ["train", "valid"]:
    os.makedirs(os.path.join(dst_base, "images", split), exist_ok=True)
    os.makedirs(os.path.join(dst_base, "labels", split), exist_ok=True)

# Kumpulkan file berdasarkan kelas (asumsikan 1 file hanya 1 kelas dominan)
label_by_class = defaultdict(list)
for lbl_file in os.listdir(src_labels):
    with open(os.path.join(src_labels, lbl_file)) as f:
        lines = f.readlines()
        if not lines:
            continue
        # Ambil hanya kelas pertama
        cls = int(float(lines[0].strip().split()[0]))
        label_by_class[cls].append(lbl_file)

# Proses pembagian per kelas
for cls, files in label_by_class.items():
    random.shuffle(files)
    train_count = int(len(files) * split_ratio)

    for i, file in enumerate(files):
        split = "train" if i < train_count else "valid"
        # Copy label
        shutil.copy(
            os.path.join(src_labels, file),
            os.path.join(dst_base, "labels", split, file)
        )
        # Copy image
        img_file = file.replace(".txt", ".jpg")
        shutil.copy(
            os.path.join(src_images, img_file),
            os.path.join(dst_base, "images", split, img_file)
        )

# Validasi distribusi hasil split
def count_classes(label_dir):
    counter = Counter()
    for lbl_file in os.listdir(label_dir):
        with open(os.path.join(label_dir, lbl_file)) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls = int(float(parts[0]))
                    counter[cls] += 1
    return counter

print("\nDistribusi Kelas:")
for split in ["train", "valid"]:
    cls_count = count_classes(os.path.join(dst_base, "labels", split))
    print(f"{split.upper()}:", dict(cls_count))

# Konfigurasi
src_images = "Praktik_Wudhu_2-3/train/images"
src_labels = "Praktik_Wudhu_2-3/train/labels"
dst_base = "Praktik_Wudhu-Processed"
split_ratio = 0.8
num_aug = 1

# Reset folder
if os.path.exists(dst_base):
    shutil.rmtree(dst_base)

os.makedirs(os.path.join(dst_base, 'images', 'train'), exist_ok=True)
os.makedirs(os.path.join(dst_base, 'images', 'valid'), exist_ok=True)
os.makedirs(os.path.join(dst_base, 'labels', 'train'), exist_ok=True)
os.makedirs(os.path.join(dst_base, 'labels', 'valid'), exist_ok=True)


#======================== Fungsi augmentasi 

# Proses file train/val
transform_pre = A.Compose([
    A.Resize(height=640, width=640, p=0.5),
    A.RandomCrop(height=600, width=600, p=0.5),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], filter_lost_elements=True))

transform_aug = A.Compose([
    A.HorizontalFlip(p=0.75),
    A.Affine(translate_percent=0.05, scale=1.0, rotate=10, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.2),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.GaussNoise(var_limit=(3.0, 7.0), p=0.3)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# --- Stratified Split berdasarkan kelas dominan ---
# Pertama, kelompokkan file label berdasarkan kelas
label_by_class = defaultdict(list)
for lbl_file in os.listdir(src_labels):
    if not lbl_file.endswith('.txt'):
        continue
    lbl_path = os.path.join(src_labels, lbl_file)
    with open(lbl_path, 'r') as f:
        lines = f.readlines()
    if not lines:
        continue
    # Asumsi: kelas dominan adalah kelas dari baris pertama
    cls = int(float(lines[0].strip().split()[0]))
    label_by_class[cls].append(lbl_file)

# Cari jumlah minimum file per kelas untuk balance
min_count = min(len(files) for files in label_by_class.values())
print("Minimum file per kelas =", min_count)

# Lakukan stratified split untuk tiap kelas
balanced_train = []  # list tuple: (filename, 'train' atau 'valid')
balanced_valid = []
for cls, files in label_by_class.items():
    random.shuffle(files)
    chosen = files[:min_count]  # ambil sejumlah file untuk kelas ini
    train_count = int(len(chosen) * split_ratio)
    for f in chosen[:train_count]:
        balanced_train.append(f)
    for f in chosen[train_count:]:
        balanced_valid.append(f)

print("Jumlah file train per kelas:", len(balanced_train))
print("Jumlah file valid per kelas:", len(balanced_valid))

# Gabungkan file train menjadi satu list (tidak perlu duplikasi karena tiap file hanya berasal dari satu kelas)
train_files = balanced_train
valid_files = balanced_valid

# Proses TRAIN (RAW + sampling PRE + sampling AUG)
for idx, file in enumerate(tqdm(train_files, desc="Processing TRAIN files")):
    base = file.replace('.txt', '')
    image_path = os.path.join(src_images, base + '.jpg')
    label_path = os.path.join(src_labels, file)

    image = cv2.imread(image_path)
    if image is None:
        continue

    with open(label_path, 'r') as f:
        lines = f.readlines()

    bboxes, class_labels = [], []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 5:
            class_id, x, y, w, h = map(float, parts)
            bboxes.append([x, y, w, h])
            class_labels.append(int(class_id))

    # 1. Simpan RAW
    raw_img_path = os.path.join(dst_base, 'images', 'train', f"{base}.jpg")
    raw_lbl_path = os.path.join(dst_base, 'labels', 'train', f"{base}.txt")
    cv2.imwrite(raw_img_path, image)
    with open(raw_lbl_path, 'w') as f:
        for cid, bbox in zip(class_labels, bboxes):
            f.write(f"{cid} {' '.join(map(str, bbox))}\n")

    # 2. Preprocessed (sampling)
    if idx % int(1 / keep_pre) == 0:
        pre = transform_pre(image=image, bboxes=bboxes, class_labels=class_labels)
        pre_img = pre['image']
        pre_name = f"{base}_pre"
        pre_img_path = os.path.join(dst_base, 'images', 'train', pre_name + ".jpg")
        pre_lbl_path = os.path.join(dst_base, 'labels', 'train', pre_name + ".txt")
        cv2.imwrite(pre_img_path, pre_img)
        with open(pre_lbl_path, 'w') as f:
            for cid, bbox in zip(pre['class_labels'], pre['bboxes']):
                f.write(f"{cid} {' '.join(map(str, bbox))}\n")

        # 3. Augmentasi (sampling)
        if idx % int(1 / keep_aug) == 0:
            for i in range(num_aug):
                aug = transform_aug(image=pre_img, bboxes=pre['bboxes'], class_labels=pre['class_labels'])
                aug_img = aug['image']
                aug_name = f"{base}_aug{i}"
                aug_img_path = os.path.join(dst_base, 'images', 'train', aug_name + ".jpg")
                aug_lbl_path = os.path.join(dst_base, 'labels', 'train', aug_name + ".txt")
                cv2.imwrite(aug_img_path, aug_img)
                with open(aug_lbl_path, 'w') as f:
                    for cid, bbox in zip(aug['class_labels'], aug['bboxes']):
                        f.write(f"{cid} {' '.join(map(str, bbox))}\n")

# Proses VALID (RAW saja)
for file in tqdm(valid_files, desc="Processing VALID files"):
    base = file.replace('.txt', '')
    image_path = os.path.join(src_images, base + '.jpg')
    label_path = os.path.join(src_labels, file)

    dst_img = os.path.join(dst_base, 'images', 'valid', base + '.jpg')
    dst_lbl = os.path.join(dst_base, 'labels', 'valid', base + '.txt')
    shutil.copy(image_path, dst_img)
    shutil.copy(label_path, dst_lbl)

def count_images_and_labels(base_dir):
    for split in ['train', 'valid']:
        img_path = os.path.join(base_dir, 'images', split)
        label_path = os.path.join(base_dir, 'labels', split)

        img_files = [f for f in os.listdir(img_path) if f.endswith(('.jpg', '.png'))]
        label_files = [f for f in os.listdir(label_path) if f.endswith('.txt')]

        print(f"[{split.upper()}] Jumlah gambar: {len(img_files)}, Jumlah label: {len(label_files)}")

target_dir = "Praktik_Wudhu-Processed"

count_images_and_labels(target_dir)

#==============Training dataset