import os
import cv2
import torch
import numpy as np
import streamlit as st

from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "dr_resnet18.pth"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR,
    "models",
    "referable_threshold.txt"
)


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="DR Screening App",
    page_icon="👁️",
    layout="wide"
)


# ==========================================
# CLASS NAMES
# ==========================================

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = models.resnet18(weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        5
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model


model = load_model()


# ==========================================
# THRESHOLD
# ==========================================

with open(THRESHOLD_PATH, "r") as f:
    referable_threshold = float(
        f.read().strip()
    )


# ==========================================
# TRANSFORM
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# QUALITY CHECK
# ==========================================

def quality_check(image):

    img = np.array(image)

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    # Sharpness
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    # Brightness
    brightness = float(
        np.mean(gray)
    )

    # Very basic exposure check
    if brightness < 25:
        brightness_status = False
    elif brightness > 240:
        brightness_status = False
    else:
        brightness_status = True

    # Blur check
    sharpness_status = sharpness >= 40

    quality_ok = (
        brightness_status
        and sharpness_status
    )

    return (
        quality_ok,
        sharpness,
        brightness
    )


# ==========================================
# TITLE
# ==========================================

st.title(
    "👁️ Diabetic Retinopathy Screening"
)

st.write(
    "AI-assisted retinal image screening prototype"
)

st.warning(
    "This application is a research prototype. "
    "It does not provide a medical diagnosis."
)


# ==========================================
# IMAGE INPUT
# ==========================================

st.subheader("📷 Capture or Upload Image")

input_method = st.radio(
    "Choose input method:",
    [
        "📷 Camera",
        "📁 Upload"
    ],
    horizontal=True
)


image = None


if input_method == "📷 Camera":

    camera_file = st.camera_input(
        "Take retinal/fundus image"
    )

    if camera_file is not None:

        image = Image.open(
            camera_file
        ).convert("RGB")


else:

    uploaded_file = st.file_uploader(
        "Upload retinal/fundus image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")


# ==========================================
# PROCESS IMAGE
# ==========================================

if image is not None:

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "Original Image"
        )

        st.image(
            image,
            use_container_width=True
        )


    # ======================================
    # QUALITY
    # ======================================

    st.subheader(
        "🔎 Image Quality Check"
    )

    quality_ok, sharpness, brightness = (
        quality_check(image)
    )

    q1, q2, q3 = st.columns(3)

    with q1:
        st.metric(
            "Sharpness",
            f"{sharpness:.1f}"
        )

    with q2:
        st.metric(
            "Brightness",
            f"{brightness:.1f}"
        )

    with q3:

        if quality_ok:
            st.success("Image Quality: PASS")
        else:
            st.error("Image Quality: POOR")


    if not quality_ok:

        st.error(
            "⚠️ Image quality is too poor for reliable "
            "screening. Please capture a clearer retinal "
            "image with better focus and lighting."
        )

        st.stop()


    # ======================================
    # PREDICTION
    # ======================================

    st.subheader(
        "🧠 DR Prediction"
    )

    input_tensor = transform(
        image
    ).unsqueeze(0).to(device)


    with torch.no_grad():

        output = model(
            input_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]


    predicted_class = int(
        torch.argmax(
            probabilities
        ).item()
    )

    confidence = float(
        probabilities[
            predicted_class
        ].item()
    )


    # ======================================
    # REFERABLE
    # ======================================

    referable_probability = float(
        probabilities[2]
        + probabilities[3]
        + probabilities[4]
    )

    referable = (
        referable_probability
        >= referable_threshold
    )


    # ======================================
    # RESULT CARDS
    # ======================================

    r1, r2, r3 = st.columns(3)

    with r1:

        st.metric(
            "DR Grade",
            str(predicted_class)
        )

    with r2:

        st.metric(
            "Category",
            CLASS_NAMES[
                predicted_class
            ]
        )

    with r3:

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )


    if referable:

        st.error(
            f"🚨 Referable DR: YES\n\n"
            f"Probability: "
            f"{referable_probability * 100:.2f}%"
        )

    else:

        st.success(
            f"✅ Referable DR: NO\n\n"
            f"Probability: "
            f"{referable_probability * 100:.2f}%"
        )


    # ======================================
    # PROBABILITIES
    # ======================================

    st.subheader(
        "📊 Class Probabilities"
    )

    for i in range(5):

        p = float(
            probabilities[i].item()
        )

        st.write(
            f"Grade {i}: "
            f"{CLASS_NAMES[i]} — "
            f"{p * 100:.2f}%"
        )

        st.progress(p)


    # ======================================
    # GRAD-CAM
    # ======================================

    st.subheader(
        "🔥 Explainability — Grad-CAM"
    )

    target_layers = [
        model.layer4[-1]
    ]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    targets = [
        ClassifierOutputTarget(
            predicted_class
        )
    ]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0]


    rgb_image = np.array(
        image.resize(
            (224, 224)
        )
    ) / 255.0


    visualization = show_cam_on_image(
        rgb_image.astype(
            np.float32
        ),
        grayscale_cam,
        use_rgb=True
    )


    c1, c2 = st.columns(2)

    with c1:

        st.image(
            image.resize(
                (224, 224)
            ),
            caption="Original"
        )

    with c2:

        st.image(
            visualization,
            caption="Grad-CAM"
        )


    # ======================================
    # EVIDENCE
    # ======================================

    st.subheader(
        "🔍 Possible Evidence Regions"
    )

    img = np.array(image)

    img_cv = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2BGR
    )

    img_cv = cv2.resize(
        img_cv,
        (512, 512)
    )

    green = img_cv[:, :, 1]


    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(
        green
    )


    # Bright regions

    bright_threshold = np.percentile(
        enhanced,
        98
    )

    bright_mask = (
        enhanced >= bright_threshold
    ).astype(
        np.uint8
    ) * 255


    # Dark regions

    dark_threshold = np.percentile(
        enhanced,
        8
    )

    dark_mask = (
        enhanced <= dark_threshold
    ).astype(
        np.uint8
    ) * 255


    kernel = np.ones(
        (3, 3),
        np.uint8
    )


    bright_mask = cv2.morphologyEx(
        bright_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_OPEN,
        kernel
    )


    evidence = img_cv.copy()


    bright_contours, _ = cv2.findContours(
        bright_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    dark_contours, _ = cv2.findContours(
        dark_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    bright_count = 0
    dark_count = 0


    for contour in bright_contours:

        area = cv2.contourArea(
            contour
        )

        if 20 <= area <= 5000:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            cv2.rectangle(
                evidence,
                (x, y),
                (x + w, y + h),
                (255, 255, 255),
                2
            )

            bright_count += 1


    for contour in dark_contours:

        area = cv2.contourArea(
            contour
        )

        if 20 <= area <= 3000:

            x, y, w, h = cv2.boundingRect(
                contour
            )

            cv2.rectangle(
                evidence,
                (x, y),
                (x + w, y + h),
                (0, 0, 0),
                2
            )

            dark_count += 1


    evidence_rgb = cv2.cvtColor(
        evidence,
        cv2.COLOR_BGR2RGB
    )


    st.image(
        evidence_rgb,
        caption="Possible Evidence Regions",
        use_container_width=True
    )


    e1, e2 = st.columns(2)

    with e1:
        st.metric(
            "Possible Bright Regions",
            bright_count
        )

    with e2:
        st.metric(
            "Possible Dark Regions",
            dark_count
        )


    # ======================================
    # FINAL SUMMARY
    # ======================================

    st.divider()

    st.subheader(
        "📄 Screening Summary"
    )

    st.write(
        f"**DR Grade:** "
        f"{predicted_class} — "
        f"{CLASS_NAMES[predicted_class]}"
    )

    st.write(
        f"**Model Confidence:** "
        f"{confidence * 100:.2f}%"
    )

    st.write(
        f"**Referable DR:** "
        f"{'YES' if referable else 'NO'}"
    )

    st.write(
        f"**Referable Probability:** "
        f"{referable_probability * 100:.2f}%"
    )

    st.write(
        f"**Decision Threshold:** "
        f"{referable_threshold:.2f}"
    )

    st.caption(
        "Possible evidence regions are algorithmic "
        "image-processing findings and are not confirmed "
        "clinical lesions."
    )