# compute_centroids.py
import numpy as np
from PIL import Image
import os

GRID = 8
SIZE = 64

def embed(path):
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    arr = np.asarray(img, dtype=np.float32)
    block = SIZE // GRID
    vals = np.zeros(GRID * GRID, dtype=np.float32)
    idx = 0
    for gy in range(GRID):
        for gx in range(GRID):
            patch = arr[gy*block:(gy+1)*block, gx*block:(gx+1)*block, :]
            vals[idx] = patch.mean()
            idx += 1
    vals -= vals.mean()
    norm = np.linalg.norm(vals)
    return vals / norm if norm > 0 else vals

def centroid(dirpath):
    embs = [embed(os.path.join(dirpath, f)) for f in os.listdir(dirpath)]
    c = np.mean(embs, axis=0)
    return c / np.linalg.norm(c)   # re-normalize the centroid too

for cls in ["classA", "classB"]:
    c = centroid(f"a_final_dataset/train/{cls}")
    print(f"val {cls}Centroid = floatArrayOf(" + ", ".join(f"{v:.6f}f" for v in c) + ")")

# --- sanity check on val split: does 0.8 actually separate the classes? ---
for cls in ["classA", "classB"]:
    cA = centroid("a_final_dataset/train/classA")
    cB = centroid("a_final_dataset/train/classB")
    for f in os.listdir(f"a_final_dataset/val/{cls}"):
        e = embed(f"a_final_dataset/val/{cls}/{f}")
        print(cls, f, "simA=%.3f" % np.dot(e, cA), "simB=%.3f" % np.dot(e, cB))