import os, pickle
import numpy as np
import faiss
import torch
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

index = faiss.read_index("photos.index")
files = pickle.load(open("files.pkl", "rb"))

while True:
    query = input("\nDescribe the memory (or type quit): ")
    if query.lower() == "quit":
        break

    inputs = processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats / feats.norm(dim=-1, keepdim=True)

    scores, ids = index.search(feats.numpy().astype("float32"), 3)

    print("Top matches:")
    for score, i in zip(scores[0], ids[0]):
        print(f"{files[i]}  (similarity {score:.3f})")
        os.startfile(os.path.join("photos", files[i]))