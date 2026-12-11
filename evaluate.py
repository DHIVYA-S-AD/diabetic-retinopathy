import os
import cv2
import torch
import numpy as np
import pandas as pd

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_DIR = "Dataset/train.images"
TEST_CSV = "Dataset/split/test.csv"
MODEL_PATH = "models/dr_resnet18.pth"
THRESHOLD_PATH = "models/referable_threshold.txt"

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")


# ============================================================
# DATASET
# ============================================================

class DRDataset(Dataset):

    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_id = row["id_code"]
        label = int(row["diagnosis"])

        image_path = os.path.join(
            self.image_dir,
            image_id + ".png"
        )

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(
                f"Could not load image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD TEST DATA
# ============================================================

test_df = pd.read_csv(TEST_CSV)

# Remove missing/corrupted images
valid_rows = []

print("\nChecking test images...")

for _, row in test_df.iterrows():

    image_path = os.path.join(
        IMAGE_DIR,
        row["id_code"] + ".png"
    )

    image = cv2.imread(image_path)

    if image is not None:
        valid_rows.append(row)

test_df = pd.DataFrame(valid_rows).reset_index(drop=True)

print(f"Valid test images: {len(test_df)}")


# ============================================================
# DATALOADER
# ============================================================

test_dataset = DRDataset(
    test_df,
    IMAGE_DIR,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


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


# ============================================================
# LOAD TUNED THRESHOLD
# ============================================================

if not os.path.exists(THRESHOLD_PATH):

    raise FileNotFoundError(
        f"Threshold file not found: {THRESHOLD_PATH}"
    )

with open(THRESHOLD_PATH, "r") as f:
    threshold = float(f.read().strip())

print(f"\nUsing tuned referable DR threshold: {threshold:.2f}")


# ============================================================
# TEST EVALUATION
# ============================================================

all_labels = []
all_predictions = []
all_referable_probs = []

print("\nRunning test evaluation...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        # Probability of DR Level 2+
        referable_probability = (
            probabilities[:, 2]
            + probabilities[:, 3]
            + probabilities[:, 4]
        )

        all_labels.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_referable_probs.extend(
            referable_probability.cpu().numpy()
        )


# ============================================================
# 5-CLASS RESULTS
# ============================================================

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_referable_probs = np.array(all_referable_probs)

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3, 4]
)

print("\n" + "=" * 60)
print("OVERALL RESULTS")
print("=" * 60)

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nCONFUSION MATRIX")
print("\nRows = Actual")
print("Columns = Predicted\n")
print(cm)

print("\n" + "=" * 60)
print("5-CLASS CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4],
        target_names=[
            "No DR (0)",
            "Mild (1)",
            "Moderate (2)",
            "Severe (3)",
            "Proliferative (4)"
        ],
        zero_division=0
    )
)


# ============================================================
# REFERABLE DR
# ============================================================

print("\n" + "=" * 60)
print("REFERABLE DR RESULTS")
print("=" * 60)

print("\nDefinition:")
print("DR Level 2 or higher = Referable DR")

# Actual referable status
actual_referable = (
    all_labels >= 2
).astype(int)

# Tuned threshold
predicted_referable = (
    all_referable_probs >= threshold
).astype(int)


# Binary confusion matrix
referable_cm = confusion_matrix(
    actual_referable,
    predicted_referable,
    labels=[0, 1]
)

TN, FP, FN, TP = referable_cm.ravel()


print("\nReferable Confusion Matrix:")
print(referable_cm)

print(f"\nTrue Negatives  : {TN}")
print(f"False Positives : {FP}")
print(f"False Negatives : {FN}")
print(f"True Positives  : {TP}")


# ============================================================
# METRICS
# ============================================================

sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0

specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

precision = TP / (TP + FP) if (TP + FP) > 0 else 0


print(f"\nSensitivity : {sensitivity * 100:.2f}%")
print(f"Specificity : {specificity * 100:.2f}%")
print(f"Precision   : {precision * 100:.2f}%")


# ============================================================
# PROJECT TARGET
# ============================================================

print("\n" + "=" * 60)
print("PROJECT TARGET CHECK")
print("=" * 60)

if sensitivity > 0.90:
    print("Sensitivity target (>90%): PASSED")
else:
    print("Sensitivity target (>90%): NOT PASSED")

if specificity > 0.85:
    print("Specificity target (>85%): PASSED")
else:
    print("Specificity target (>85%): NOT PASSED")


if sensitivity > 0.90 and specificity > 0.85:

    print("\n*** BOTH PROJECT TARGETS PASSED ***")

else:

    print("\n*** PROJECT TARGETS NOT FULLY PASSED ***")


print("\n" + "=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)