import os, pickle
import numpy as np
import faiss
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

folder = "photos"
files = [f for f in os.listdir(folder)
         if f.lower().endswith((".jpg", ".jpeg", ".png"))]
print("Photos found:", len(files))

vectors = []
for i, name in enumerate(files):
    image = Image.open(os.path.join(folder, name)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats / feats.norm(dim=-1, keepdim=True)
    vectors.append(feats[0].numpy())
    print(f"{i+1}/{len(files)} done: {name}")

index = faiss.IndexFlatIP(len(vectors[0]))
index.add(np.array(vectors).astype("float32"))

faiss.write_index(index, "photos.index")
pickle.dump(files, open("files.pkl", "wb"))
print("Index saved!")