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
    files = [f for f in os.listdir(dirpath) if not f.startswith(".")]
    embs = [embed(os.path.join(dirpath, f)) for f in files]
    c = np.mean(embs, axis=0)
    return c / np.linalg.norm(c)

cA = centroid("classA")
cB = centroid("classB")

print("val classACentroid = floatArrayOf(" + ", ".join(f"{v:.6f}f" for v in cA) + ")")
print("val classBCentroid = floatArrayOf(" + ", ".join(f"{v:.6f}f" for v in cB) + ")")