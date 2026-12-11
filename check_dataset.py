import os
import pandas as pd

# Dataset paths
CSV_PATH = "Dataset/train.csv"
IMAGE_DIR = "Dataset/train.images"


# Check CSV
if not os.path.exists(CSV_PATH):
    print("❌ train.csv not found!")
    exit()

df = pd.read_csv(CSV_PATH)

print("=" * 50)
print("        DR DATASET CHECK")
print("=" * 50)

print(f"\nCSV rows: {len(df)}")

# Find image files
extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

image_files = []

for file in os.listdir(IMAGE_DIR):
    if any(file.endswith(ext) for ext in extensions):
        image_files.append(file)

print(f"Images found: {len(image_files)}")

# Create image ID set
image_ids = set()

for file in image_files:
    image_id = os.path.splitext(file)[0]
    image_ids.add(image_id)

# Check CSV IDs against images
matched = 0
missing = []

for image_id in df["id_code"]:
    image_id = str(image_id)

    if image_id in image_ids:
        matched += 1
    else:
        missing.append(image_id)

print(f"Matched images: {matched}")
print(f"Missing images: {len(missing)}")

# Diagnosis distribution
print("\nDR CLASS DISTRIBUTION")
print("-" * 30)

counts = df["diagnosis"].value_counts().sort_index()

for diagnosis, count in counts.items():
    print(f"Grade {diagnosis}: {count}")

print("\n" + "=" * 50)

if matched > 0:
    print("✅ Dataset check completed!")
else:
    print("❌ No images matched with CSV!")

print("=" * 50)