import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image

IMG_SIZE = 224
BASE_DATA_DIR = "dataset/final_dataset_nit/final_dataset_nit"
ASSET_DIR = "app/src/main/assets"

print("Loading trained 3-class model face_classifier_3class.keras...")
model = tf.keras.models.load_model("face_classifier_3class.keras")

# Create inference model that outputs BOTH probabilities and normalized 128-d embeddings
inf_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
inf_x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescaling")(inf_input)
base_model = model.get_layer("mobilenetv2_1.00_224")
inf_x = base_model(inf_x, training=False)
inf_x = layers.GlobalAveragePooling2D(name="global_avg_pool")(inf_x)
dense_feat = model.get_layer("dense_features")(inf_x)
bn_feat = model.get_layer("batch_norm")(dense_feat)

# L2 Normalize the embedding vector for unit-sphere cosine similarity
norm_emb = tf.math.l2_normalize(bn_feat, axis=-1, name="normalized_embedding")
probs = model.get_layer("predictions")(bn_feat)

dual_model = models.Model(inputs=inf_input, outputs=[probs, norm_emb], name="DualOutputFaceRecognizer")
dual_model.summary()

# Compute high-precision templates from the base images
def compute_template(class_folder):
    files = [os.path.join(class_folder, f) for f in os.listdir(class_folder) if f.endswith(".png")]
    embs = []
    for f in files:
        img = Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.expand_dims(np.array(img, dtype=np.float32), 0)
        _, emb = dual_model(arr)
        embs.append(emb.numpy()[0])
    c = np.mean(embs, axis=0)
    return c / np.linalg.norm(c)

print("Computing Class A Template...")
template_A = compute_template(os.path.join(BASE_DATA_DIR, "train/classA"))
print("Computing Class B Template...")
template_B = compute_template(os.path.join(BASE_DATA_DIR, "train/classB"))

np.save("template_a.npy", template_A)
np.save("template_b.npy", template_B)
print(f"Saved template_a.npy and template_b.npy. Template cosine similarity: {np.dot(template_A, template_B):.4f}")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(dual_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("face_classifier.tflite", "wb") as f:
    f.write(tflite_model)
print(f"Saved face_classifier.tflite ({len(tflite_model)/1024/1024:.2f} MB)")

# Copy assets to Android
os.makedirs(ASSET_DIR, exist_ok=True)
shutil.copy2("face_classifier.tflite", os.path.join(ASSET_DIR, "face_classifier.tflite"))
shutil.copy2("template_a.npy", os.path.join(ASSET_DIR, "template_a.npy"))
shutil.copy2("template_b.npy", os.path.join(ASSET_DIR, "template_b.npy"))

print("Copied all assets to app/src/main/assets!")

