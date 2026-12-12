import json, pickle, time
import numpy as np, faiss, torch
from transformers import CLIPModel, CLIPProcessor
from sentence_transformers import SentenceTransformer

clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
tm = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("photos.index")
files = pickle.load(open("files.pkl", "rb"))
caps = json.load(open("captions.json"))
cap_list = [caps.get(f, "") for f in files]
cap_vecs = tm.encode(cap_list, normalize_embeddings=True)
tests = json.load(open("queries.json"))

def norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

def clip_s(q):
    inp = proc(text=[q], return_tensors="pt", padding=True)
    with torch.no_grad():
        v = clip.get_text_features(**inp)
    if not torch.is_tensor(v):
        v = v.pooler_output
    v = v / v.norm(dim=-1, keepdim=True)
    s, ids = index.search(v.numpy().astype("float32"), len(files))
    out = np.zeros(len(files))
    out[ids[0]] = s[0]
    return out

def cap_s(q):
    return cap_vecs @ tm.encode([q], normalize_embeddings=True)[0]

def key_s(q):
    w = set(q.lower().split())
    return np.array([len(w & set(c.lower().split())) for c in cap_list], dtype=float)

methods = {
    "Keyword": key_s,
    "CLIP only": clip_s,
    "Hybrid": lambda q: 0.5 * norm(clip_s(q)) + 0.5 * norm(cap_s(q)),
}
clip_s("warm up")
print(f"{'Method':<10} {'P@5':>6} {'R@10':>6} {'MRR':>6} {'ms/query':>9}")
for name, fn in methods.items():
    p5, r10, rr, t = [], [], [], 0
    for t_ in tests:
        rel = {list(caps)[n - 1] for n in t_["relevant"]}
        start = time.time()
        order = np.argsort(-fn(t_["query"]), kind="stable")
        t += time.time() - start
        ranked = [files[i] for i in order]
        p5.append(len(rel & set(ranked[:5])) / 5)
        r10.append(len(rel & set(ranked[:10])) / len(rel))
        pos = [k + 1 for k, f in enumerate(ranked) if f in rel]
        rr.append(1 / pos[0] if pos else 0)
    print(f"{name:<10} {np.mean(p5):>6.2f} {np.mean(r10):>6.2f} "
        f"{np.mean(rr):>6.2f} {1000 * t / len(tests):>9.1f}")