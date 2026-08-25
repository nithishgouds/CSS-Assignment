import os
import numpy as np
from PIL import Image
import tensorflow as tf

interp = tf.lite.Interpreter(model_path="app/src/main/assets/face_classifier.tflite")
interp.allocate_tensors()

in_idx = interp.get_input_details()[0]["index"]
out_details = interp.get_output_details()

# Find which output is prob [1, 3] and which is emb [1, 128]
if out_details[0]["shape"][-1] == 3:
    prob_idx = out_details[0]["index"]
    emb_idx = out_details[1]["index"]
else:
    prob_idx = out_details[1]["index"]
    emb_idx = out_details[0]["index"]

template_A = np.load("app/src/main/assets/template_a.npy")
template_B = np.load("app/src/main/assets/template_b.npy")

def classify_face(img_path_or_arr):
    if isinstance(img_path_or_arr, str):
        img = Image.open(img_path_or_arr).convert("RGB")
    else:
        img = img_path_or_arr
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    
    interp.set_tensor(in_idx, arr)
    interp.invoke()
    
    probs = interp.get_tensor(prob_idx)[0]
    emb = interp.get_tensor(emb_idx)[0]
    emb /= np.linalg.norm(emb)
    
    simA = float(np.dot(emb, template_A))
    simB = float(np.dot(emb, template_B))
    
    # Dual Verification Decision:
    # 1. Cosine similarity threshold >= 0.70
    # 2. Probability threshold >= 0.70
    pA, pB, pU = probs[0], probs[1], probs[2]
    
    if pA >= 0.70 and simA >= 0.70 and simA > simB + 0.10:
        return "Class A", pA, simA, simB
    elif pB >= 0.70 and simB >= 0.70 and simB > simA + 0.10:
        return "Class B", pB, simA, simB
    else:
        return "Not Recognized", max(pU, max(pA, pB)), simA, simB

base_dir = "dataset/final_dataset_nit/final_dataset_nit/test"

print("--- EVALUATION ON TEST CLASS A (50 images) ---")
resA = [classify_face(os.path.join(base_dir, "classA", f))[0] for f in os.listdir(os.path.join(base_dir, "classA"))]
print(f"Class A Accuracy: {resA.count('Class A')} / {len(resA)}")

print("\n--- EVALUATION ON TEST CLASS B (50 images) ---")
resB = [classify_face(os.path.join(base_dir, "classB", f))[0] for f in os.listdir(os.path.join(base_dir, "classB"))]
print(f"Class B Accuracy: {resB.count('Class B')} / {len(resB)}")

print("\n--- EVALUATION ON TEST UNKNOWN (50 images) ---")
resU = [classify_face(os.path.join(base_dir, "unknown", f))[0] for f in os.listdir(os.path.join(base_dir, "unknown"))]
print(f"Unknown Rejection: {resU.count('Not Recognized')} / {len(resU)}")

