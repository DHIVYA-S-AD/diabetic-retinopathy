import os
import pandas as pd
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from PIL import Image

from sklearn.metrics import confusion_matrix


# ============================================================
# SETTINGS
# ============================================================

IMAGE_DIR = "Dataset/train.images"
VAL_CSV = "Dataset/split/validation.csv"
MODEL_PATH = "models/dr_resnet18.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ============================================================
# FIND IMAGE
# ============================================================

def find_image(image_id):

    for ext in [".jpg", ".jpeg", ".png"]:

        path = os.path.join(
            IMAGE_DIR,
            image_id + ext
        )

        if os.path.exists(path):
            return path

    return None


# ============================================================
# DATASET
# ============================================================

class DRDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)
        self.transform = transform

        valid_rows = []

        print()
        print("Checking validation images...")

        for _, row in self.data.iterrows():

            image_id = str(row["id_code"])

            image_path = find_image(image_id)

            if image_path is None:

                print(
                    "Missing image:",
                    image_id
                )

                continue

            try:

                image = Image.open(image_path)

                image.verify()

                valid_rows.append(row)

            except Exception:

                print(
                    "Corrupted image:",
                    image_id
                )

        self.data = pd.DataFrame(
            valid_rows
        ).reset_index(drop=True)

        print(
            "Valid validation images:",
            len(self.data)
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_id = str(row["id_code"])

        label = int(row["diagnosis"])

        image_path = find_image(image_id)

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

val_dataset = DRDataset(
    VAL_CSV,
    transform
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading trained ResNet18...")


model = models.resnet18(
    weights=None
)

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    NUM_CLASSES
)


model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model = model.to(DEVICE)

model.eval()


# ============================================================
# GET PROBABILITIES
# ============================================================

all_labels = []
all_referable_probabilities = []


print()
print("Calculating validation probabilities...")


with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # ----------------------------------------------------
        # Referable DR probability
        #
        # Level 0 + 1 = Non-referable
        # Level 2 + 3 + 4 = Referable
        # ----------------------------------------------------

        referable_probability = (
            probabilities[:, 2]
            + probabilities[:, 3]
            + probabilities[:, 4]
        )


        all_referable_probabilities.extend(
            referable_probability.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


all_labels = np.array(
    all_labels
)

all_referable_probabilities = np.array(
    all_referable_probabilities
)


# ============================================================
# CONVERT ACTUAL LABELS TO BINARY
# ============================================================

actual_referable = (
    all_labels >= 2
).astype(int)


# ============================================================
# TEST DIFFERENT THRESHOLDS
# ============================================================

results = []


thresholds = np.arange(
    0.10,
    0.91,
    0.01
)


for threshold in thresholds:

    predicted_referable = (
        all_referable_probabilities >= threshold
    ).astype(int)


    cm = confusion_matrix(
        actual_referable,
        predicted_referable,
        labels=[0, 1]
    )


    tn, fp, fn, tp = cm.ravel()


    # --------------------------------------------------------
    # Sensitivity
    # --------------------------------------------------------

    if (tp + fn) > 0:

        sensitivity = (
            tp /
            (tp + fn)
        )

    else:

        sensitivity = 0.0


    # --------------------------------------------------------
    # Specificity
    # --------------------------------------------------------

    if (tn + fp) > 0:

        specificity = (
            tn /
            (tn + fp)
        )

    else:

        specificity = 0.0


    results.append(
        {
            "threshold": threshold,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn
        }
    )


# ============================================================
# FIND BEST THRESHOLD
# ============================================================
#
# Requirement:
#
# Specificity >= 85%
#
# Among those thresholds, choose the one with the
# highest sensitivity.
#
# ============================================================

valid_results = [

    result

    for result in results

    if result["specificity"] >= 0.85

]


if len(valid_results) == 0:

    print()
    print(
        "No threshold achieved specificity >= 85%."
    )

    best_result = max(
        results,
        key=lambda x: x["specificity"]
    )

else:

    best_result = max(
        valid_results,
        key=lambda x: (
            x["sensitivity"],
            x["specificity"]
        )
    )


# ============================================================
# PRINT BEST RESULT
# ============================================================

print()
print("=" * 60)
print("BEST REFERABLE DR THRESHOLD")
print("=" * 60)

print()

print(
    f"Best threshold: "
    f"{best_result['threshold']:.2f}"
)

print(
    f"Sensitivity: "
    f"{best_result['sensitivity'] * 100:.2f}%"
)

print(
    f"Specificity: "
    f"{best_result['specificity'] * 100:.2f}%"
)

print()

print(
    f"True Negatives : "
    f"{best_result['tn']}"
)

print(
    f"False Positives: "
    f"{best_result['fp']}"
)

print(
    f"False Negatives: "
    f"{best_result['fn']}"
)

print(
    f"True Positives : "
    f"{best_result['tp']}"
)


# ============================================================
# TARGET CHECK
# ============================================================

print()
print("=" * 60)
print("TARGET CHECK")
print("=" * 60)

print()

if best_result["sensitivity"] > 0.90:

    print(
        "Sensitivity >90%: PASSED"
    )

else:

    print(
        "Sensitivity >90%: NOT YET PASSED"
    )


if best_result["specificity"] > 0.85:

    print(
        "Specificity >85%: PASSED"
    )

else:

    print(
        "Specificity >85%: NOT YET PASSED"
    )


# ============================================================
# SHOW TOP THRESHOLDS
# ============================================================

print()
print("=" * 60)
print("TOP THRESHOLDS WITH SPECIFICITY >= 85%")
print("=" * 60)

sorted_results = sorted(
    valid_results,
    key=lambda x: x["sensitivity"],
    reverse=True
)


for result in sorted_results[:10]:

    print(
        f"Threshold: {result['threshold']:.2f} | "
        f"Sensitivity: {result['sensitivity'] * 100:.2f}% | "
        f"Specificity: {result['specificity'] * 100:.2f}%"
    )


# ============================================================
# SAVE THRESHOLD
# ============================================================

threshold_file = "models/referable_threshold.txt"

with open(
    threshold_file,
    "w"
) as f:

    f.write(
        f"{best_result['threshold']:.2f}"
    )


print()
print(
    "Best threshold saved to:"
)

print(
    threshold_file
)

print()
print("=" * 60)
print("THRESHOLD TUNING COMPLETE")
print("=" * 60)