import os
import numpy as np
from PIL import Image
import sklearn.datasets

print("Fetching LFW faces...")
lfw = sklearn.datasets.fetch_lfw_people(min_faces_per_person=15, resize=1.0)
print(f"Total LFW faces available: {len(lfw.images)}")

base_dir = "dataset/final_dataset_nit/final_dataset_nit"
train_unknown_dir = os.path.join(base_dir, "train", "unknown")
val_unknown_dir = os.path.join(base_dir, "val", "unknown")
test_unknown_dir = os.path.join(base_dir, "test", "unknown")

for d in [train_unknown_dir, val_unknown_dir, test_unknown_dir]:
    os.makedirs(d, exist_ok=True)

# Select 500 diverse faces
indices = np.random.RandomState(42).permutation(len(lfw.images))[:500]

# 400 train, 50 val, 50 test
train_indices = indices[:400]
val_indices = indices[400:450]
test_indices = indices[450:500]

def save_faces(idxs, out_dir):
    for i, idx in enumerate(idxs):
        face_arr = lfw.images[idx]
        # Normalize to 0-255 uint8
        norm_img = ((face_arr - face_arr.min()) / (face_arr.max() - face_arr.min() + 1e-6) * 255.0).astype(np.uint8)
        im = Image.fromarray(norm_img).convert("RGB")
        im = im.resize((512, 512), Image.Resampling.BILINEAR)
        im.save(os.path.join(out_dir, f"unknown_{i:04d}.png"))

print(f"Saving 400 training unknown faces to {train_unknown_dir}...")
save_faces(train_indices, train_unknown_dir)

print(f"Saving 50 validation unknown faces to {val_unknown_dir}...")
save_faces(val_indices, val_unknown_dir)

print(f"Saving 50 test unknown faces to {test_unknown_dir}...")
save_faces(test_indices, test_unknown_dir)

print("Unknown face dataset prepared successfully!")

