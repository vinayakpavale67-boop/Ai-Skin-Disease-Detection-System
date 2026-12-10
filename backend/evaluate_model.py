import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

import matplotlib.pyplot as plt


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "skin_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "model",
    "class_names.txt"
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "evaluation"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ==========================================
# LOAD CLASS NAMES
# ==========================================

with open(
    CLASS_NAMES_PATH,
    "r"
) as file:

    class_names = [
        line.strip()
        for line in file
        if line.strip()
    ]

print("\nClasses:")
print(class_names)


# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")


# ==========================================
# LOAD VALIDATION DATASET
# ==========================================

print("\nLoading validation dataset...")

validation_dataset = tf.keras.utils.image_dataset_from_directory(

    DATASET_DIR,

    validation_split=0.20,

    subset="validation",

    seed=123,

    image_size=(224, 224),

    batch_size=16,

    label_mode="int"
)


print(
    "\nValidation images:",
    validation_dataset.cardinality().numpy() * 16
)


# ==========================================
# PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = []
y_pred = []


for images, labels in validation_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(
        labels.numpy()
    )

    y_pred.extend(
        predicted_classes
    )


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n================================")
print("CLASSIFICATION REPORT")
print("================================\n")


report = classification_report(

    y_true,

    y_pred,

    target_names=class_names,

    digits=4
)

print(report)


# Save report
report_path = os.path.join(
    RESULTS_DIR,
    "classification_report.txt"
)

with open(
    report_path,
    "w"
) as file:

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(
        report
    )


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n================================")
print("CONFUSION MATRIX")
print("================================\n")

print(cm)


# ==========================================
# PLOT CONFUSION MATRIX
# ==========================================

plt.figure(
    figsize=(10, 8)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Skin Disease Classification - Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(class_names)
)

plt.xticks(
    tick_marks,
    class_names,
    rotation=45
)

plt.yticks(
    tick_marks,
    class_names
)


# Display numbers
threshold = cm.max() / 2

for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(

            j,

            i,

            str(cm[i, j]),

            horizontalalignment="center",

            color="white"
            if cm[i, j] > threshold
            else "black"
        )


plt.ylabel(
    "Actual Class"
)

plt.xlabel(
    "Predicted Class"
)

plt.tight_layout()


confusion_matrix_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    confusion_matrix_path,
    dpi=300
)

plt.close()


# ==========================================
# FINAL
# ==========================================

print("\n================================")
print("EVALUATION COMPLETED")
print("================================")

print(
    "\nClassification report:"
)

print(
    report_path
)

print(
    "\nConfusion matrix:"
)

print(
    confusion_matrix_path
)