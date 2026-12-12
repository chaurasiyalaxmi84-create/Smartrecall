import json, pickle
import numpy as np
import faiss
import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from transformers import CLIPModel, CLIPProcessor
from sentence_transformers import SentenceTransformer

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
text_model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("photos.index")
files = pickle.load(open("files.pkl", "rb"))
captions = json.load(open("captions.json"))
moods = json.load(open("moods.json"))
caption_list = [captions.get(f, "") for f in files]
caption_vecs = text_model.encode(caption_list, normalize_embeddings=True)

def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

app = FastAPI()
app.mount("/photos", StaticFiles(directory="photos"), name="photos")

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/search")
def search(q: str, mood: str = "", k: int = 6):
    inputs = proc(text=[q], return_tensors="pt", padding=True)
    with torch.no_grad():
        v = clip.get_text_features(**inputs)
    if not torch.is_tensor(v):
        v = v.pooler_output
    v = v / v.norm(dim=-1, keepdim=True)

    scores, ids = index.search(v.numpy().astype("float32"), len(files))
    clip_scores = np.zeros(len(files))
    clip_scores[ids[0]] = scores[0]

    qv = text_model.encode([q], normalize_embeddings=True)[0]
    cap_scores = caption_vecs @ qv

    final = 0.5 * norm(clip_scores) + 0.5 * norm(cap_scores)
    if mood:
        mask = np.array([mood in moods.get(f, []) for f in files])
        final = np.where(mask, final, -1.0)

    top = [i for i in np.argsort(-final)[:k] if final[i] >= 0]
    return [{"file": files[i], "caption": caption_list[i],
             "moods": moods.get(files[i], []),
             "score": round(float(final[i]), 3)} for i in top]