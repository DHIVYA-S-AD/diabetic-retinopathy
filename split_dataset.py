import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
CSV_PATH = "Dataset/train.csv"
IMAGE_DIR = "Dataset/train.images"
OUTPUT_DIR = "Dataset/split"

# Create output folders
for folder in [
    "train",
    "validation",
    "test"
]:
    os.makedirs(
        os.path.join(OUTPUT_DIR, folder),
        exist_ok=True
    )

# Read CSV
df = pd.read_csv(CSV_PATH)

# Find available images
available_images = []

BAD_IMAGES = {"6fb656d506b2"}

for _, row in df.iterrows():

    image_id = str(row["id_code"])
    diagnosis = int(row["diagnosis"])
    if image_id in BAD_IMAGES:
        continue

    found_file = None

    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        path = os.path.join(
            IMAGE_DIR,
            image_id + ext
        )

        if os.path.exists(path):
            found_file = path
            break

    if found_file:
        available_images.append({
            "id_code": image_id,
            "diagnosis": diagnosis,
            "path": found_file
        })

# Convert to DataFrame
data = pd.DataFrame(available_images)

print("=" * 50)
print("DATASET SPLITTING")
print("=" * 50)

print(f"\nAvailable images: {len(data)}")

# 70% train, 30% temporary
train_df, temp_df = train_test_split(
    data,
    test_size=0.30,
    random_state=42,
    stratify=data["diagnosis"]
)

# 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["diagnosis"]
)

# Save CSV files
train_df.to_csv(
    os.path.join(OUTPUT_DIR, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(OUTPUT_DIR, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(OUTPUT_DIR, "test.csv"),
    index=False
)

print(f"\nTraining images   : {len(train_df)}")
print(f"Validation images : {len(val_df)}")
print(f"Test images       : {len(test_df)}")

print("\nDR distribution:")
print("\nTraining:")
print(train_df["diagnosis"].value_counts().sort_index())

print("\nValidation:")
print(val_df["diagnosis"].value_counts().sort_index())

print("\nTest:")
print(test_df["diagnosis"].value_counts().sort_index())

print("\n" + "=" * 50)
print("✅ DATASET SPLIT COMPLETED")
print("=" * 50)