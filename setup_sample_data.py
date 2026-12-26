import os
import numpy as np
from PIL import Image, ImageDraw

classes = ["glioma", "meningioma", "notumor", "pituitary"]
splits = {"Training": 20, "Testing": 8}

for split, count in splits.items():
    for cls in classes:
        folder = os.path.join("dataset", split, cls)
        os.makedirs(folder, exist_ok=True)
        for i in range(count):
            # Create a dark grayscale brain-like oval on black background
            arr = np.random.randint(0, 20, (224, 224), dtype=np.uint8)
            img = Image.fromarray(arr, mode="L")
            draw = ImageDraw.Draw(img)
            draw.ellipse([40, 25, 184, 199], fill=80, outline=130, width=3)

            # Add distinct synthetic spots so the model can learn during this test run
            if cls == "glioma":
                draw.ellipse([70, 60, 110, 100], fill=220)
            elif cls == "meningioma":
                draw.ellipse([130, 50, 165, 85], fill=235)
            elif cls == "pituitary":
                draw.ellipse([98, 120, 126, 148], fill=245)

            img.convert("RGB").save(os.path.join(folder, f"{cls}_{i}.jpg"))

print("Sample dataset created in ./dataset/")
