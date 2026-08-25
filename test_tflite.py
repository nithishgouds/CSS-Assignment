import tensorflow as tf
import numpy as np
import os
import random
from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================

TFLITE_MODEL = "face_classifier.tflite"
LABELS_FILE = "labels.txt"
TEST_DIR = "dataset/final_dataset_nit/final_dataset_nit/test"
IMG_SIZE = 224

# ==========================================
# LOAD LABELS
# ==========================================

with open(LABELS_FILE, "r") as f:
    labels = [line.strip() for line in f if line.strip()]

print("Labels:", labels)

# ==========================================
# LOAD TFLITE MODEL
# ==========================================

interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("\nInput details:", input_details[0]["shape"], input_details[0]["dtype"])
print("Output details:", output_details[0]["shape"], output_details[0]["dtype"])

# ==========================================
# TEST SAMPLES FROM TEST SET
# ==========================================

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
all_test_images = []

for class_folder in ["classA", "classB"]:
    folder_path = os.path.join(TEST_DIR, class_folder)
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            all_test_images.append((os.path.join(folder_path, filename), class_folder))

random.seed(42)
selected_images = random.sample(all_test_images, 4)

for image_path, actual_folder in selected_images:
    image = Image.open(image_path).convert("RGB")
    image_resized = image.resize((IMG_SIZE, IMG_SIZE))

    input_data = np.array(image_resized, dtype=np.float32)
    input_data = np.expand_dims(input_data, axis=0)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details[0]["index"])[0]

    predicted_index = int(np.argmax(output_data))
    confidence = float(output_data[predicted_index])
    predicted_label = labels[predicted_index]

    actual_label_map = {"classA": "Class A", "classB": "Class B"}
    actual_label = actual_label_map[actual_folder]

    print("\n====================================")
    print("Image:             ", os.path.basename(image_path))
    print("Actual:            ", actual_label)
    print("Prediction:        ", predicted_label)
    print(f"Class A confidence: {output_data[0] * 100:.2f}%")
    print(f"Class B confidence: {output_data[1] * 100:.2f}%")
    print(f"Final confidence:   {confidence * 100:.2f}%")

