import os
import tensorflow as tf
import numpy as np

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.utils.class_weight import compute_class_weight


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "model"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "skin_disease_model_v2.keras"
)

CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "class_names_v2.txt"
)


# ==========================================
# SETTINGS
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 123

INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 5


# ==========================================
# LOAD DATASET
# ==========================================

print("======================================")
print("LOADING DATASET")
print("======================================")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names

print("\nClasses:")
print(class_names)

print("\nNumber of classes:", len(class_names))


# ==========================================
# SAVE CLASS NAMES
# ==========================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

with open(
    CLASS_NAMES_PATH,
    "w"
) as file:

    for class_name in class_names:
        file.write(class_name + "\n")


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ],
    name="data_augmentation"
)


# ==========================================
# PREPROCESSING
# ==========================================

def preprocess_dataset(images, labels):

    images = tf.cast(
        images,
        tf.float32
    )

    images = preprocess_input(
        images
    )

    return images, labels


train_dataset = train_dataset.map(
    preprocess_dataset,
    num_parallel_calls=tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.map(
    preprocess_dataset,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# DATA AUGMENTATION
# ==========================================

train_dataset = train_dataset.map(
    lambda images, labels: (
        data_augmentation(images, training=True),
        labels
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# CLASS WEIGHTS
# ==========================================

print("\n======================================")
print("CALCULATING CLASS WEIGHTS")
print("======================================")

class_counts = np.zeros(
    len(class_names),
    dtype=np.int64
)

for _, labels in train_dataset.unbatch():

    label = int(
        labels.numpy()
    )

    class_counts[label] += 1


print("\nClass distribution:")

for i, class_name in enumerate(class_names):

    print(
        f"{class_name}: {class_counts[i]}"
    )


classes = np.arange(
    len(class_names)
)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=np.repeat(
        classes,
        class_counts
    )
)

class_weights = {
    i: float(class_weights_array[i])
    for i in range(len(class_names))
}


print("\nClass weights:")

for i, class_name in enumerate(class_names):

    print(
        f"{class_name}: "
        f"{class_weights[i]:.4f}"
    )


# ==========================================
# PERFORMANCE
# ==========================================

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ==========================================
# MOBILE NET V2
# ==========================================

print("\n======================================")
print("LOADING MOBILENETV2")
print("======================================")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False


# ==========================================
# MODEL
# ==========================================

inputs = layers.Input(
    shape=(224, 224, 3)
)

x = base_model(
    inputs,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(
    0.4
)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs
)


# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ==========================================
# CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]


# ==========================================
# INITIAL TRAINING
# ==========================================

print("\n======================================")
print("STARTING INITIAL TRAINING")
print("======================================")

history1 = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)


# ==========================================
# FINE TUNING
# ==========================================

print("\n======================================")
print("STARTING FINE-TUNING")
print("======================================")


base_model.trainable = True


# Freeze first 100 layers
for layer in base_model.layers[:100]:

    layer.trainable = False


# Keep BatchNormalization frozen
for layer in base_model.layers:

    if isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = False


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


history2 = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)


# ==========================================
# LOAD BEST MODEL
# ==========================================

model = tf.keras.models.load_model(
    MODEL_PATH
)


# ==========================================
# FINAL VALIDATION
# ==========================================

print("\n======================================")
print("FINAL MODEL EVALUATION")
print("======================================")

loss, accuracy = model.evaluate(
    validation_dataset,
    verbose=1
)

print(
    f"\nFinal Validation Accuracy: "
    f"{accuracy * 100:.2f}%"
)


# ==========================================
# COMPLETE
# ==========================================

print("\n======================================")
print("MODEL V2 TRAINING COMPLETED")
print("======================================")

print(
    "Model saved at:"
)

print(
    MODEL_PATH
)

print(
    "\nClasses saved at:"
)

print(
    CLASS_NAMES_PATH
)