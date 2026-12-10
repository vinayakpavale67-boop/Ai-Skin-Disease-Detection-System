import os
import shutil
import pandas as pd

# ==============================
# PATHS
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

IMAGE_DIR = os.path.join(
    DATASET_DIR,
    "ISIC2018_Task3_Training_Input",
    "ISIC2018_Task3_Training_Input"
)


GROUND_TRUTH_DIR = os.path.join(
    DATASET_DIR,
    "ISIC2018_Task3_Training_GroundTruth"
)

OUTPUT_DIR = os.path.join(
    DATASET_DIR,
    "processed"
)

# ==============================
# FIND CSV FILE
# ==============================

csv_file = None

for root, dirs, files in os.walk(GROUND_TRUTH_DIR):

    for file in files:

        if file.lower().endswith(".csv"):

            csv_file = os.path.join(root, file)

            break

    if csv_file:
        break


if csv_file is None:

    print("❌ Ground truth CSV file not found.")

    exit()


print("CSV Found:")
print(csv_file)


# ==============================
# READ CSV
# ==============================

df = pd.read_csv(csv_file)

print("\nDataset information:")
print(df.head())

print("\nTotal images:")
print(len(df))


# ==============================
# DISEASE CLASSES
# ==============================

classes = [
    "MEL",
    "NV",
    "BCC",
    "AKIEC",
    "BKL",
    "DF",
    "VASC"
]


# ==============================
# CREATE OUTPUT FOLDERS
# ==============================

for disease_class in classes:

    folder = os.path.join(
        OUTPUT_DIR,
        disease_class
    )

    os.makedirs(
        folder,
        exist_ok=True
    )


# ==============================
# PROCESS IMAGES
# ==============================

processed = 0
missing = 0


for index, row in df.iterrows():

    image_id = row["image"]

    # Find image
    image_path = None

    possible_extensions = [
        ".jpg",
        ".jpeg",
        ".JPG",
        ".JPEG"
    ]

    for extension in possible_extensions:

        test_path = os.path.join(
            IMAGE_DIR,
            image_id + extension
        )

        if os.path.exists(test_path):

            image_path = test_path

            break


    if image_path is None:

        missing += 1

        continue


    # Find class
    disease_class = None

    for class_name in classes:

        if row[class_name] == 1:

            disease_class = class_name

            break


    if disease_class is None:

        continue


    # Destination
    destination_folder = os.path.join(
        OUTPUT_DIR,
        disease_class
    )


    destination_path = os.path.join(
        destination_folder,
        os.path.basename(image_path)
    )


    # Copy image
    shutil.copy2(
        image_path,
        destination_path
    )


    processed += 1


    # Progress
    if processed % 500 == 0:

        print(
            f"Processed: {processed}"
        )


# ==============================
# FINAL RESULT
# ==============================

print("\n==============================")
print("DATASET PREPARATION COMPLETE")
print("==============================")

print(
    f"Images processed: {processed}"
)

print(
    f"Images missing: {missing}"
)

print(
    f"\nProcessed dataset location:\n{OUTPUT_DIR}"
)