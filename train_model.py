import tensorflow as tf
from tensorflow.keras import layers, models
import os
import shutil

# ==========================================
# CONFIGURATION
# ==========================================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20

# Dataset paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(SCRIPT_DIR, "dataset", "final_dataset_nit", "final_dataset_nit")
if not os.path.exists(DATASET_ROOT):
    DATASET_ROOT = os.path.join("dataset", "final_dataset_nit", "final_dataset_nit")

TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
VAL_DIR = os.path.join(DATASET_ROOT, "val")
TEST_DIR = os.path.join(DATASET_ROOT, "test")

MODEL_NAME = os.path.join(SCRIPT_DIR, "face_classifier.keras")
TFLITE_NAME = os.path.join(SCRIPT_DIR, "face_classifier.tflite")
LABELS_NAME = os.path.join(SCRIPT_DIR, "labels.txt")

ASSETS_DIR = os.path.join(SCRIPT_DIR, "app", "src", "main", "assets")

print("Dataset paths:")
print("  Train:", TRAIN_DIR)
print("  Val:  ", VAL_DIR)
print("  Test: ", TEST_DIR)

# ==========================================
# LOAD DATASETS
# ==========================================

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

# ==========================================
# CHECK CLASS ORDER
# ==========================================

class_names = train_ds.class_names

print("\nDetected class order:")
for i, name in enumerate(class_names):
    print(f"{i} -> {name}")

# Expected:
# 0 -> classA
# 1 -> classB

# ==========================================
# CREATE labels.txt
# ==========================================

label_map = {
    "classA": "Class A",
    "classB": "Class B"
}

with open(LABELS_NAME, "w") as f:
    for class_name in class_names:
        f.write(label_map[class_name] + "\n")

print("\nlabels.txt created:")
with open(LABELS_NAME, "r") as f:
    print(f.read())

# ==========================================
# OPTIMIZE DATA PIPELINE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.0417),  # approximately ±15 degrees
    layers.RandomBrightness(0.2)
], name="augmentation")

# ==========================================
# LOAD MOBILENETV2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained model
base_model.trainable = False

# ==========================================
# BUILD MODEL
# ==========================================

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    data_augmentation,

    layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    ),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dropout(0.3),

    layers.Dense(2, activation="softmax")
])

# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# TRAIN
# ==========================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# TEST
# ==========================================

loss, accuracy = model.evaluate(test_ds)

print("\n================================")
print("FINAL TEST RESULTS")
print("================================")
print(f"Test Loss:     {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# SAVE KERAS MODEL
# ==========================================

model.save(MODEL_NAME)
print(f"\nSaved: {MODEL_NAME}")

# ==========================================
# CONVERT TO TFLITE
# ==========================================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Mobile optimization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_NAME, "wb") as f:
    f.write(tflite_model)

print(f"Saved: {TFLITE_NAME}")

# Copy to assets folder if it exists
if os.path.exists(ASSETS_DIR):
    dest_tflite = os.path.join(ASSETS_DIR, "face_classifier.tflite")
    shutil.copyfile(TFLITE_NAME, dest_tflite)
    print(f"Copied {TFLITE_NAME} to {dest_tflite}")

print("\n================================")
print("TRAINING COMPLETE!")
print("================================")
print("Generated files:")
print("1.", TFLITE_NAME)
print("2.", LABELS_NAME)

