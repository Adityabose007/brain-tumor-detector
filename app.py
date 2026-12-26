import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Brain Tumor Detector", page_icon="🧠")
st.title("Brain Tumor MRI Detector")
st.caption("Educational demo only — not intended for medical diagnosis.")

@st.cache_resource
def load_model(path="brain_tumor_resnet18.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint["class_names"]
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(class_names))
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, class_names, device

try:
    model, class_names, device = load_model()
except FileNotFoundError:
    st.error("Model file 'brain_tumor_resnet18.pth' not found. Run train.py first.")
    st.stop()

uploaded_file = st.file_uploader("Upload an MRI scan (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Scan", use_container_width=True)

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tensor = tf(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(tensor)[0], dim=0)
        conf, idx = torch.max(probs, 0)

    st.subheader(f"Prediction: {class_names[idx].upper()}")
    st.write(f"Confidence: {conf.item() * 100:.2f}%")
    st.bar_chart({name: float(probs[i]) for i, name in enumerate(class_names)})
