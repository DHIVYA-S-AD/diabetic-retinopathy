import os
import cv2
import torch
import numpy as np

from torchvision import models
from torch import nn

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# SETTINGS
# ============================================================

IMAGE_DIR = "Dataset/train.images"
MODEL_PATH = "models/dr_resnet18.pth"
OUTPUT_DIR = "outputs/gradcam"

IMAGE_SIZE = 224
NUM_CLASSES = 5

CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# ============================================================
# FIND VALID IMAGE
# ============================================================

print("\nSearching for a valid retinal image...")

if not os.path.exists(IMAGE_DIR):
    raise FileNotFoundError(
        f"Image directory not found:\n{IMAGE_DIR}"
    )

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

if len(image_files) == 0:
    raise ValueError(
        f"No retinal images found in:\n{IMAGE_DIR}"
    )


IMAGE_PATH = None
image = None

for filename in image_files:

    candidate_path = os.path.join(
        IMAGE_DIR,
        filename
    )

    test_image = cv2.imread(candidate_path)

    if test_image is not None:
        IMAGE_PATH = candidate_path
        image = test_image
        break


if IMAGE_PATH is None:
    raise ValueError(
        "No readable retinal image was found."
    )

print(f"Selected image: {IMAGE_PATH}")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained ResNet18...")

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("Model loaded successfully.")


# ============================================================
# PREPROCESS IMAGE
# ============================================================

print("\nPreprocessing image...")

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

resized_image = cv2.resize(
    image_rgb,
    (IMAGE_SIZE, IMAGE_SIZE)
)

rgb_image = (
    resized_image.astype(
        np.float32
    ) / 255.0
)


# ============================================================
# NORMALIZATION
# ============================================================

mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

normalized_image = (
    rgb_image - mean
) / std


input_tensor = torch.from_numpy(
    normalized_image.transpose(2, 0, 1)
).float().unsqueeze(0)

input_tensor = input_tensor.to(device)


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning prediction...")

with torch.no_grad():

    output = model(input_tensor)

    probabilities = torch.softmax(
        output,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[
        0,
        predicted_class
    ].item()


# ============================================================
# DISPLAY PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("DR PREDICTION")
print("=" * 60)

print(
    f"Predicted Grade : {predicted_class}"
)

print(
    f"Diagnosis       : {CLASS_NAMES[predicted_class]}"
)

print(
    f"Confidence      : {confidence * 100:.2f}%"
)

print("\nClass probabilities:")

for i, class_name in enumerate(CLASS_NAMES):

    probability = probabilities[
        0,
        i
    ].item()

    print(
        f"{class_name:<20}: "
        f"{probability * 100:.2f}%"
    )


# ============================================================
# GRAD-CAM
# ============================================================

print("\nGenerating Grad-CAM...")

# Last convolutional block of ResNet18
target_layers = [
    model.layer4[-1]
]

# Target the class predicted by the model
targets = [
    ClassifierOutputTarget(predicted_class)
]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]


# ============================================================
# CREATE GRAD-CAM OVERLAY
# ============================================================

visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)


# ============================================================
# SAVE OUTPUTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

base_name = os.path.splitext(
    os.path.basename(IMAGE_PATH)
)[0]


original_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_original.png"
)

gradcam_output = os.path.join(
    OUTPUT_DIR,
    f"{base_name}_gradcam.png"
)


# Save original image
cv2.imwrite(
    original_output,
    cv2.cvtColor(
        resized_image,
        cv2.COLOR_RGB2BGR
    )
)


# Save Grad-CAM image
cv2.imwrite(
    gradcam_output,
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("GRAD-CAM COMPLETE")
print("=" * 60)

print(
    f"\nOriginal image saved to:"
)

print(original_output)

print(
    f"\nGrad-CAM image saved to:"
)

print(gradcam_output)

print("\n" + "=" * 60)
print("EXPLAINABILITY ANALYSIS COMPLETE")
print("=" * 60)