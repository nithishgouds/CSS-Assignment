import os
import numpy as np
from PIL import Image
import tensorflow as tf

interp = tf.lite.Interpreter(model_path="app/src/main/assets/face_classifier.tflite")
interp.allocate_tensors()

in_idx = interp.get_input_details()[0]["index"]
out_idx = interp.get_output_details()[0]["index"]

print(f"Input Details: {interp.get_input_details()}")
print(f"Output Details: {interp.get_output_details()}")

def predict(img_path_or_arr):
    if isinstance(img_path_or_arr, str):
        img = Image.open(img_path_or_arr).convert("RGB")
    else:
        img = img_path_or_arr
    img = img.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    interp.set_tensor(in_idx, arr)
    interp.invoke()
    probs = interp.get_tensor(out_idx)[0]
    return probs

base_dir = "dataset/final_dataset_nit/final_dataset_nit/test"

print("\n--- SAMPLE CLASS A PREDICTIONS ---")
for f in os.listdir(os.path.join(base_dir, "classA"))[:5]:
    p = predict(os.path.join(base_dir, "classA", f))
    pred_cls = ["Class A", "Class B", "Not Recognized"][np.argmax(p)]
    print(f"{f}: pred={pred_cls} | [P(A)={p[0]:.4f}, P(B)={p[1]:.4f}, P(Unknown)={p[2]:.4f}]")

print("\n--- SAMPLE CLASS B PREDICTIONS ---")
for f in os.listdir(os.path.join(base_dir, "classB"))[:5]:
    p = predict(os.path.join(base_dir, "classB", f))
    pred_cls = ["Class A", "Class B", "Not Recognized"][np.argmax(p)]
    print(f"{f}: pred={pred_cls} | [P(A)={p[0]:.4f}, P(B)={p[1]:.4f}, P(Unknown)={p[2]:.4f}]")

print("\n--- SAMPLE UNKNOWN / STRANGER PREDICTIONS ---")
for f in os.listdir(os.path.join(base_dir, "unknown"))[:5]:
    p = predict(os.path.join(base_dir, "unknown", f))
    pred_cls = ["Class A", "Class B", "Not Recognized"][np.argmax(p)]
    print(f"{f}: pred={pred_cls} | [P(A)={p[0]:.4f}, P(B)={p[1]:.4f}, P(Unknown)={p[2]:.4f}]")

