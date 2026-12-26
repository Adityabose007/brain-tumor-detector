import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

MODEL_PATH = "brain_tumor_resnet18.pth"

def predict_mri(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint['class_names']

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, len(class_names))
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(input_tensor)[0], dim=0)
        conf, idx = torch.max(probs, 0)

    print(f"\nImage: {image_path}")
    print(f"Prediction: {class_names[idx]} (Confidence: {conf.item()*100:.2f}%)")

if __name__ == "__main__":
    predict_mri(sys.argv[1] if len(sys.argv) > 1 else "dataset/Testing/glioma/glioma_0.jpg")
