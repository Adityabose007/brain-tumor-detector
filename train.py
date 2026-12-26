import os, torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
tr = datasets.ImageFolder("dataset/Training", transform=tf)
tr_l = DataLoader(tr, batch_size=16, shuffle=True)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters(): p.requires_grad = False
model.fc = nn.Sequential(nn.Linear(model.fc.in_features, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(tr.classes)))
model = model.to(device)
opt, crit = optim.Adam(model.fc.parameters(), lr=0.001), nn.CrossEntropyLoss()
for e in range(3):
    model.train(); l_sum = c = t = 0
    for x, y in tr_l:
        x, y = x.to(device), y.to(device); opt.zero_grad(); out = model(x); loss = crit(out, y); loss.backward(); opt.step()
        l_sum += loss.item(); _, p = torch.max(out, 1); t += y.size(0); c += (p == y).sum().item()
    print(f"Epoch [{e+1}/3] | Loss: {l_sum/len(tr_l):.4f} | Acc: {100*c/t:.2f}%")
torch.save({'model_state_dict': model.state_dict(), 'class_names': tr.classes}, "brain_tumor_resnet18.pth")
print("Model saved!")
