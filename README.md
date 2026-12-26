# Brain Tumor MRI Detector

A deep learning web application that classifies brain MRI scans into four categories using a fine-tuned **PyTorch ResNet18** model and an interactive **Streamlit** interface.

## Overview

This project uses transfer learning to detect and classify brain tumors from MRI images. Users can upload an MRI scan through the web interface to receive real-time predictions across four classes:

- **Glioma**
- **Meningioma**
- **Pituitary Tumor**
- **No Tumor**

## Tech Stack

- **Language:** Python 3
- **Deep Learning:** PyTorch, Torchvision (ResNet18)
- **Web Interface:** Streamlit
- **Dataset:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

## Project Structure

```text
brain-tumor-detector/
├── app.py                     # Streamlit web application
├── train.py                   # Model training script
├── brain_tumor_resnet18.pth   # Trained ResNet18 weights (generated after training)
├── dataset/                   # Dataset directory (excluded from Git)
│   ├── Training/
│   └── Testing/
├── .gitignore
└── README.md
