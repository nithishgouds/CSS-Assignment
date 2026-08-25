import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ==============================================================================
# CONFIGURATION
# ==============================================================================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 12
EPOCHS_PHASE2 = 18

BASE_DATA_DIR = "dataset/final_dataset_nit/final_dataset_nit"
TRAIN_DIR = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR = os.path.join(BASE_DATA_DIR, "val")
TEST_DIR = os.path.join(BASE_DATA_DIR, "test")

MODEL_NAME = "face_classifier_3class.keras"
TFLITE_NAME = "face_classifier.tflite"
LABELS_NAME = "labels.txt"
ASSET_DIR = "app/src/main/assets"

print("=" * 60)
print("TRAINING 3-CLASS OPEN-SET FACE CLASSIFIER")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPUs available: {tf.config.list_physical_devices('GPU')}")
print("=" * 60)

# ==============================================================================
# LOAD DATASETS
# ==============================================================================
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
print(f"Discovered Classes: {class_names}")
assert class_names == ["classA", "classB", "unknown"], f"Unexpected class order: {class_names}"

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==============================================================================
# DATA AUGMENTATION & PRETRAINED BACKBONE
# ==============================================================================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.12),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomBrightness(0.20),
    layers.RandomContrast(0.20),
], name="data_augmentation")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
x = data_augmentation(inputs)
x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="rescaling")(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
x = layers.Dropout(0.35, name="dropout_1")(x)
x = layers.Dense(128, activation="relu", name="dense_features")(x)
x = layers.BatchNormalization(name="batch_norm")(x)
x = layers.Dropout(0.25, name="dropout_2")(x)
outputs = layers.Dense(3, activation="softmax", dtype="float32", name="predictions")(x)

model = models.Model(inputs, outputs, name="OpenSetFaceClassifier")
model.summary()

# ==============================================================================
# PHASE 1: TRAIN TOP LAYERS
# ==============================================================================
print("\n>>> Phase 1: Training Classification Head (Backbone Frozen)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_p1 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
]

history_p1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE1,
    callbacks=callbacks_p1
)

# ==============================================================================
# PHASE 2: FINE-TUNING MOBILENETV2
# ==============================================================================
print("\n>>> Phase 2: Fine-Tuning Top 45 Layers of MobileNetV2...")
base_model.trainable = True
for layer in base_model.layers[:-45]:
    layer.trainable = False

print(f"Total layers in base_model: {len(base_model.layers)}")
print(f"Trainable layers in base_model: {sum(1 for l in base_model.layers if l.trainable)}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_p2 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
]

history_p2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_PHASE2,
    callbacks=callbacks_p2
)

# ==============================================================================
# EVALUATION ON TEST SET
# ==============================================================================
print("\n" + "=" * 60)
print("EVALUATING MODEL ON TEST SET")
print("=" * 60)

test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# Detailed Confusion Matrix
all_preds = []
all_labels = []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    all_preds.extend(np.argmax(preds, axis=1))
    all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

for i, cname in enumerate(class_names):
    mask = (all_labels == i)
    acc = np.mean(all_preds[mask] == all_labels[mask])
    print(f"Class '{cname}' Accuracy: {acc * 100:.2f}% ({np.sum(all_preds[mask] == all_labels[mask])}/{np.sum(mask)})")

# ==============================================================================
# EXPORT KERAS & TFLITE MODELS
# ==============================================================================
print("\n>>> Exporting Models...")
# Strip augmentation for inference
inference_inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
inf_x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inference_inputs)
inf_x = base_model(inf_x, training=False)
inf_x = layers.GlobalAveragePooling2D()(inf_x)
inf_x = model.get_layer("dense_features")(inf_x)
inf_x = model.get_layer("batch_norm")(inf_x)
inf_outputs = model.get_layer("predictions")(inf_x)

inference_model = models.Model(inference_inputs, inf_outputs, name="OpenSetFaceClassifier_Inference")
inference_model.save(MODEL_NAME)
print(f"Saved Keras inference model: {MODEL_NAME}")

# TFLite Conversion
converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float32]
tflite_model = converter.convert()

with open(TFLITE_NAME, "wb") as f:
    f.write(tflite_model)
print(f"Converted and saved TFLite model: {TFLITE_NAME} ({len(tflite_model) / 1024 / 1024:.2f} MB)")

# Save labels
labels = ["Class A", "Class B", "Not Recognized"]
with open(LABELS_NAME, "w") as f:
    for label in labels:
        f.write(label + "\n")
print(f"Saved labels: {LABELS_NAME}")

# Copy to Android assets
os.makedirs(ASSET_DIR, exist_ok=True)
shutil.copy2(TFLITE_NAME, os.path.join(ASSET_DIR, TFLITE_NAME))
shutil.copy2(LABELS_NAME, os.path.join(ASSET_DIR, LABELS_NAME))
print(f"Successfully copied {TFLITE_NAME} and {LABELS_NAME} to {ASSET_DIR}!")

print("\n" + "=" * 60)
print("TRAINING AND DEPLOYMENT COMPLETE!")
print("=" * 60)

