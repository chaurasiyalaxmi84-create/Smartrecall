import json, pickle
import numpy as np
import faiss
import torch
from transformers import CLIPModel, CLIPProcessor

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

index = faiss.read_index("photos.index")
files = pickle.load(open("files.pkl", "rb"))
img = index.reconstruct_n(0, index.ntotal)

moods = ["cozy and calm", "happy and festive", "peaceful and relaxing",
         "romantic", "lonely and quiet", "busy and energetic",
         "dramatic and moody", "bright and colorful"]
prompts = [f"a photo that feels {m}" for m in moods]

inputs = proc(text=prompts, return_tensors="pt", padding=True)
with torch.no_grad():
    t = clip.get_text_features(**inputs)
if not torch.is_tensor(t):
    t = t.pooler_output
t = (t / t.norm(dim=-1, keepdim=True)).numpy()

logits = 100 * img @ t.T
probs = np.exp(logits - logits.max(1, keepdims=True))
probs = probs / probs.sum(1, keepdims=True)

result = {}
for f, p in zip(files, probs):
    top = np.argsort(-p)[:2]
    result[f] = [moods[i] for i in top]
    print(f, "->", ", ".join(result[f]))

json.dump(result, open("moods.json", "w"), indent=2)
print("Moods saved!")