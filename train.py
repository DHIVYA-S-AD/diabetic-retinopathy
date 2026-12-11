import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


# ============================================================
# 1. PATHS
# ============================================================

IMAGE_DIR = "Dataset/train.images"
SPLIT_DIR = "Dataset/split"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. SETTINGS
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 5
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ============================================================
# 3. FIND IMAGE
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
# 4. CHECK IMAGE
# ============================================================

def check_image(image_path):

    try:

        image = Image.open(image_path)

        # Force PIL to read the complete image
        image.verify()

        return True

    except Exception:

        return False


# ============================================================
# 5. DATASET CLASS
# ============================================================

class DRDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None
    ):

        self.image_dir = image_dir
        self.transform = transform

        original_data = pd.read_csv(csv_file)

        valid_rows = []

        print()
        print(
            "Checking images in:",
            csv_file
        )

        for _, row in original_data.iterrows():

            image_id = str(row["id_code"])

            image_path = find_image(image_id)

            if image_path is None:

                print(
                    "Missing image:",
                    image_id
                )

                continue

            if not check_image(image_path):

                print(
                    "Corrupted image:",
                    image_id
                )

                continue

            valid_rows.append(row)

        self.data = pd.DataFrame(
            valid_rows
        ).reset_index(drop=True)

        print(
            "Valid images:",
            len(self.data)
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_id = str(row["id_code"])

        label = int(row["diagnosis"])

        image_path = find_image(image_id)

        # Open image
        image = Image.open(
            image_path
        ).convert("RGB")

        # Apply transforms
        if self.transform:

            image = self.transform(image)

        return image, label


# ============================================================
# 6. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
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


val_transform = transforms.Compose([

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
# 7. CSV FILES
# ============================================================

train_csv = os.path.join(
    SPLIT_DIR,
    "train.csv"
)

val_csv = os.path.join(
    SPLIT_DIR,
    "validation.csv"
)

test_csv = os.path.join(
    SPLIT_DIR,
    "test.csv"
)


# ============================================================
# 8. LOAD DATASETS
# ============================================================

train_dataset = DRDataset(
    train_csv,
    IMAGE_DIR,
    train_transform
)

val_dataset = DRDataset(
    val_csv,
    IMAGE_DIR,
    val_transform
)

test_dataset = DRDataset(
    test_csv,
    IMAGE_DIR,
    val_transform
)


print()
print("=" * 50)
print("DATASET SUMMARY")
print("=" * 50)

print(
    "Train:",
    len(train_dataset)
)

print(
    "Validation:",
    len(val_dataset)
)

print(
    "Test:",
    len(test_dataset)
)

print("=" * 50)


# ============================================================
# 9. DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 10. LOAD RESNET18
# ============================================================

print()
print("Loading ResNet18...")


try:

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

except Exception as e:

    print()
    print(
        "Could not download pretrained weights."
    )

    print(
        "Using ResNet18 without pretrained weights."
    )

    print(
        "Reason:",
        e
    )

    model = models.resnet18(
        weights=None
    )


# ============================================================
# 11. CHANGE FINAL LAYER
# ============================================================

num_features = model.fc.in_features

model.fc = nn.Linear(
    num_features,
    NUM_CLASSES
)

model = model.to(DEVICE)


# ============================================================
# 12. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 13. OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 14. TRAINING
# ============================================================

print()
print("=" * 50)
print("STARTING TRAINING")
print("=" * 50)
print()


best_val_accuracy = 0.0


for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAINING MODE
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0

    train_correct = 0
    train_total = 0


    for images, labels in train_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)


        # Clear gradients
        optimizer.zero_grad()


        # Forward pass
        outputs = model(images)


        # Loss
        loss = criterion(
            outputs,
            labels
        )


        # Backpropagation
        loss.backward()


        # Update weights
        optimizer.step()


        # Statistics
        running_loss += loss.item()


        _, predicted = torch.max(
            outputs,
            1
        )


        train_total += labels.size(0)


        train_correct += (
            predicted == labels
        ).sum().item()


    train_loss = (
        running_loss /
        len(train_loader)
    )


    train_accuracy = (
        100.0 *
        train_correct /
        train_total
    )


    # --------------------------------------------------------
    # VALIDATION MODE
    # --------------------------------------------------------

    model.eval()

    validation_loss = 0.0

    val_correct = 0
    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            validation_loss += loss.item()


            _, predicted = torch.max(
                outputs,
                1
            )


            val_total += labels.size(0)


            val_correct += (
                predicted == labels
            ).sum().item()


    val_loss = (
        validation_loss /
        len(val_loader)
    )


    val_accuracy = (
        100.0 *
        val_correct /
        val_total
    )


    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
    )

    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.2f}%"
    )

    print("-" * 50)


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy


        model_path = os.path.join(
            MODEL_DIR,
            "dr_resnet18.pth"
        )


        torch.save(
            model.state_dict(),
            model_path
        )


        print(
            "Best model saved:"
        )

        print(
            model_path
        )

        print(
            f"Best Validation Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )

        print("-" * 50)


# ============================================================
# 15. TRAINING COMPLETE
# ============================================================

print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print()

print(
    "Model saved at:"
)

print(
    os.path.join(
        MODEL_DIR,
        "dr_resnet18.pth"
    )
)

print("=" * 60)