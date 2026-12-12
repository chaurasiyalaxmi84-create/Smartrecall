import os, json, pickle
import numpy as np
import faiss
import torch
from transformers import CLIPModel, CLIPProcessor
from sentence_transformers import SentenceTransformer

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
text_model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("photos.index")
files = pickle.load(open("files.pkl", "rb"))
captions = json.load(open("captions.json"))

if index.ntotal != len(files):
    raise SystemExit("Index and file list do not match. Run index_photos.py again.")

caption_list = [captions.get(f, "") for f in files]
caption_vecs = text_model.encode(caption_list, normalize_embeddings=True)

def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

while True:
    query = input("\nDescribe the memory (or type quit): ")
    if query.lower() == "quit":
        break

    inputs = proc(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        q = clip.get_text_features(**inputs)
    if not torch.is_tensor(q):
        q = q.pooler_output
    q = q / q.norm(dim=-1, keepdim=True)
    scores, ids = index.search(q.numpy().astype("float32"), len(files))
    clip_scores = np.zeros(len(files))
    clip_scores[ids[0]] = scores[0]

    qv = text_model.encode([query], normalize_embeddings=True)[0]
    cap_scores = caption_vecs @ qv

    final = 0.5 * norm(clip_scores) + 0.5 * norm(cap_scores)
    top = np.argsort(-final)[:3]

    print("Top matches:")
    for i in top:
        print(files[i])
        print("   caption:", caption_list[i])
        print(f"   clip {clip_scores[i]:.3f} | caption {cap_scores[i]:.3f} | final {final[i]:.3f}")
        os.startfile(os.path.join("photos", files[i]))