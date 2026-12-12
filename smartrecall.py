import torch
import transformers
import sentence_transformers
import faiss
import PIL
import fastapi
import pandas

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("FAISS:", faiss.__version__)
print("Pillow:", PIL.__version__)
print("FastAPI:", fastapi.__version__)
print("All libraries working!")