import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "dr_resnet18.pth")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "referable_threshold.txt")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "prediction")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# CLASS NAMES
# =========================
CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}


# =========================
# LOAD MODEL
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 5)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)
model.eval()


# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# LOAD THRESHOLD
# =========================
with open(THRESHOLD_PATH, "r") as f:
    referable_threshold = float(f.read().strip())


# =========================
# GET IMAGE PATH
# =========================
if len(sys.argv) < 2:
    print("Usage:")
    print("python src/predict.py path_to_image")
    sys.exit(1)

image_path = sys.argv[1]

if not os.path.exists(image_path):
    print("ERROR: Image not found:")
    print(image_path)
    sys.exit(1)


# =========================
# LOAD IMAGE
# =========================
image = Image.open(image_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(device)


# =========================
# PREDICTION
# =========================
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)[0]

predicted_class = int(torch.argmax(probabilities).item())
confidence = float(probabilities[predicted_class].item())


# =========================
# REFERABLE DR
# Level 2+
# =========================
referable_probability = float(
    probabilities[2] +
    probabilities[3] +
    probabilities[4]
)

referable = referable_probability >= referable_threshold


# =========================
# PRINT RESULTS
# =========================
print("\n==============================")
print("      DR SCREENING RESULT")
print("==============================")

print(f"Image           : {os.path.basename(image_path)}")
print(f"Predicted Grade : {predicted_class}")
print(f"DR Category     : {CLASS_NAMES[predicted_class]}")
print(f"Confidence      : {confidence * 100:.2f}%")

print("\nClass Probabilities:")

for i in range(5):
    print(
        f"  {i} - {CLASS_NAMES[i]:20s}: "
        f"{probabilities[i].item() * 100:.2f}%"
    )

print("\nReferable DR probability:")
print(f"  {referable_probability * 100:.2f}%")

print(f"\nThreshold: {referable_threshold:.2f}")

if referable:
    print("Referable DR   : YES")
else:
    print("Referable DR   : NO")


# =========================
# SAVE ORIGINAL IMAGE
# =========================
base_name = os.path.splitext(
    os.path.basename(image_path)
)[0]

original_path = os.path.join(
    OUTPUT_DIR,
    base_name + "_original.png"
)

image.save(original_path)


# =========================
# GRAD-CAM
# =========================
target_layers = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

targets = [
    ClassifierOutputTarget(predicted_class)
]

grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]


# Resize original image
rgb_image = np.array(image.resize((224, 224))) / 255.0

visualization = show_cam_on_image(
    rgb_image.astype(np.float32),
    grayscale_cam,
    use_rgb=True
)

gradcam_path = os.path.join(
    OUTPUT_DIR,
    base_name + "_gradcam.png"
)

Image.fromarray(visualization).save(gradcam_path)


# =========================
# LESION / EVIDENCE DETECTION
# =========================
img_cv = cv2.imread(image_path)

if img_cv is not None:

    img_cv = cv2.resize(img_cv, (512, 512))

    green = img_cv[:, :, 1]

    # Enhance contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(green)

    # -------------------------
    # Bright regions
    # -------------------------
    bright_threshold = np.percentile(
        enhanced,
        98
    )

    bright_mask = (
        enhanced >= bright_threshold
    ).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)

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

    # -------------------------
    # Dark regions
    # -------------------------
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

    # -------------------------
    # Evidence overlay
    # -------------------------
    evidence = img_cv.copy()

    bright_contours, _ = cv2.findContours(
        bright_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    bright_count = 0

    for contour in bright_contours:

        area = cv2.contourArea(contour)

        if 20 <= area <= 5000:

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                evidence,
                (x, y),
                (x + w, y + h),
                (255, 255, 255),
                2
            )

            bright_count += 1


    dark_contours, _ = cv2.findContours(
        dark_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    dark_count = 0

    for contour in dark_contours:

        area = cv2.contourArea(contour)

        if 20 <= area <= 3000:

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                evidence,
                (x, y),
                (x + w, y + h),
                (0, 0, 0),
                2
            )

            dark_count += 1


    evidence_path = os.path.join(
        OUTPUT_DIR,
        base_name + "_evidence.png"
    )

    cv2.imwrite(
        evidence_path,
        evidence
    )

    print("\nPossible evidence regions:")
    print(f"  Bright regions : {bright_count}")
    print(f"  Dark regions   : {dark_count}")


# =========================
# OUTPUT PATHS
# =========================
print("\n==============================")
print("Saved outputs:")
print(f"Original : {original_path}")
print(f"Grad-CAM : {gradcam_path}")

if img_cv is not None:
    print(f"Evidence : {evidence_path}")

print("==============================")
print("\nScreening pipeline completed.")