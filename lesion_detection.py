import os
import cv2
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

IMAGE_DIR = "Dataset/train.images"
OUTPUT_DIR = "outputs/lesions"

IMAGE_SIZE = 512


# ============================================================
# FIND VALID RETINAL IMAGE
# ============================================================

print("Searching for retinal image...")

if not os.path.exists(IMAGE_DIR):
    raise FileNotFoundError(
        f"Image directory not found: {IMAGE_DIR}"
    )

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if not image_files:
    raise ValueError("No retinal images found.")

image_path = None
image = None

for filename in image_files:

    path = os.path.join(
        IMAGE_DIR,
        filename
    )

    img = cv2.imread(path)

    if img is not None:
        image_path = path
        image = img
        break

if image is None:
    raise ValueError("No readable retinal image found.")

print(f"Selected image: {image_path}")


# ============================================================
# RESIZE
# ============================================================

image = cv2.resize(
    image,
    (IMAGE_SIZE, IMAGE_SIZE)
)


# ============================================================
# GREEN CHANNEL
# ============================================================

# Green channel often provides useful retinal contrast
green = image[:, :, 1]


# ============================================================
# CONTRAST ENHANCEMENT
# ============================================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

enhanced = clahe.apply(green)


# ============================================================
# BRIGHT REGION DETECTION
# ============================================================

# Threshold bright retinal regions
bright_threshold = np.percentile(
    enhanced,
    98
)

bright_mask = (
    enhanced >= bright_threshold
).astype(np.uint8) * 255


# Remove tiny noise
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (5, 5)
)

bright_mask = cv2.morphologyEx(
    bright_mask,
    cv2.MORPH_OPEN,
    kernel
)

bright_mask = cv2.morphologyEx(
    bright_mask,
    cv2.MORPH_CLOSE,
    kernel
)


# ============================================================
# DARK REGION DETECTION
# ============================================================

dark_threshold = np.percentile(
    enhanced,
    8
)

dark_mask = (
    enhanced <= dark_threshold
).astype(np.uint8) * 255


dark_mask = cv2.morphologyEx(
    dark_mask,
    cv2.MORPH_OPEN,
    kernel
)


# ============================================================
# FIND BRIGHT REGION CONTOURS
# ============================================================

bright_contours, _ = cv2.findContours(
    bright_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# ============================================================
# FIND DARK REGION CONTOURS
# ============================================================

dark_contours, _ = cv2.findContours(
    dark_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# ============================================================
# CREATE VISUALIZATION
# ============================================================

visualization = image.copy()

bright_count = 0
dark_count = 0


# ============================================================
# BRIGHT EVIDENCE
# ============================================================

for contour in bright_contours:

    area = cv2.contourArea(contour)

    if 20 <= area <= 5000:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            visualization,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            2
        )

        bright_count += 1


# ============================================================
# DARK EVIDENCE
# ============================================================

for contour in dark_contours:

    area = cv2.contourArea(contour)

    if 20 <= area <= 3000:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            visualization,
            (x, y),
            (x + w, y + h),
            (0, 0, 0),
            2
        )

        dark_count += 1


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

base_name = os.path.splitext(
    os.path.basename(image_path)
)[0]


original_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_original.png"
)

bright_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_bright_mask.png"
)

dark_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_dark_mask.png"
)

evidence_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_evidence.png"
)


cv2.imwrite(
    original_output,
    image
)

cv2.imwrite(
    bright_output,
    bright_mask
)

cv2.imwrite(
    dark_output,
    dark_mask
)

cv2.imwrite(
    evidence_output,
    visualization
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("LESION / EVIDENCE DETECTION")
print("=" * 60)

print(
    f"Possible bright regions : {bright_count}"
)

print(
    f"Possible dark regions   : {dark_count}"
)

print("\nNote:")
print(
    "These are image-processing based suspicious regions, "
    "not confirmed clinical lesions."
)

print("\nOutputs:")

print(original_output)
print(bright_output)
print(dark_output)
print(evidence_output)

print("\n" + "=" * 60)
print("EVIDENCE DETECTION COMPLETE")
print("=" * 60)