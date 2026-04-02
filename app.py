import streamlit as st
import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import json
import os

# ── PAGE CONFIG ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stonex Stone Classifier 148-class excluding stage 1 (12 classes)",
    page_icon="🪨",
    layout="centered"
)

# ── MODEL DEFINITION (must match training exactly) ─────────────────
class StoneClassifier(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ── LOAD MODEL (cached so it only loads once) ──────────────────────
@st.cache_resource
def load_model(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Get class names and num_classes from checkpoint
    class_names = checkpoint.get("class_names", None)
    num_classes  = checkpoint.get("num_classes",  148)

    backbone = timm.create_model("vit_base_patch14_dinov2", pretrained=False)
    backbone.reset_classifier(0)

    model = StoneClassifier(backbone, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names, num_classes


# ── INFERENCE TRANSFORM (same as val_transform in training) ────────
infer_transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


def predict(model, image: Image.Image, class_names, top_k: int = 5):
    img_tensor = infer_transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(img_tensor), dim=1)[0]
    topk_probs, topk_idx = torch.topk(probs, k=top_k)
    results = []
    for idx, prob in zip(topk_idx.numpy(), topk_probs.numpy()):
        name = class_names[idx] if class_names else f"Class {idx}"
        results.append({"class": name, "confidence": float(prob) * 100})
    return results


# ── UI ─────────────────────────────────────────────────────────────
st.title("🪨 Stonex Stone Classifier 148-class excluding stage 1 (12 classes)")
st.markdown("**DINOv2 ViT-Base · 148 Stone Classes**")
st.divider()

# Checkpoint path input
st.sidebar.header("⚙️ Model Settings")
checkpoint_path = st.sidebar.text_input(
    "Checkpoint path (.pth)",
    value="stonex_148class_best.pth",
    help="Path to your downloaded .pth checkpoint file"
)
top_k = st.sidebar.slider("Top-K predictions", min_value=1, max_value=10, value=5)

# Load model
if not os.path.exists(checkpoint_path):
    st.warning(
        f"⚠️ Checkpoint not found at `{checkpoint_path}`\n\n"
        "Please place your `stonex_148class_best.pth` file in the same folder as `app.py`, "
        "or update the path in the sidebar."
    )
    st.stop()

with st.spinner("Loading model..."):
    model, class_names, num_classes = load_model(checkpoint_path)

st.sidebar.success(f"✅ Model loaded · {num_classes} classes")

# Image upload
st.subheader("Upload a stone image")
uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("Classifying..."):
            results = predict(model, image, class_names, top_k=top_k)

        st.subheader("🔍 Predictions")
        for i, r in enumerate(results):
            label = f"#{i+1}  {r['class']}"
            st.progress(
                int(r["confidence"]),
                text=f"{label}  —  {r['confidence']:.2f}%"
            )

    # Table view
    st.divider()
    st.subheader("📊 Full Results Table")
    st.table(
        {
            "Rank": [f"#{i+1}" for i in range(len(results))],
            "Stone Class": [r["class"] for r in results],
            "Confidence (%)": [f"{r['confidence']:.2f}" for r in results],
        }
    )

else:
    st.info("👆 Upload an image to get started.")

st.divider()
st.caption("Stonex · DINOv2 ViT-Base · val_acc = 87.21% @ epoch 11")