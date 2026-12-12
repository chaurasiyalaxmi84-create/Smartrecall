# SmartRecall

A memory-based fuzzy search system for personal photo collections using Vision-Language Models.

Instead of searching photos with exact keywords, you describe them the way you remember them (for example, "a happy day outdoors") and SmartRecall finds the best matches.
![SmartRecall search results](ss7.png)





![SmartRecall screenshot](ss8.png)



## How it works

1. CLIP/BLIP (via Hugging Face) generates a description for each photo.
2. Photos and search queries are embedded into the same vector space.
3. FAISS finds the closest photos using cosine similarity.
4. Hybrid search combines keyword matching with CLIP search for better results.
5. Mood labels let you filter photos by mood.

## Tech stack

Python, PyTorch, CLIP/BLIP, Hugging Face Transformers, FAISS, FastAPI, HTML/CSS/JavaScript

## Project files

- `index_photos.py` - builds the photo index
- `caption_photos.py` - generates captions for photos
- `mood_labels.py` - assigns mood labels
- `search_photos.py` - basic CLIP search
- `hybrid_search.py` - hybrid keyword + CLIP search
- `evalute.py` - compares Keyword, CLIP-only, and Hybrid search
- `app.py` and `index.html` - web app
- `queries.json` - test queries

## How to run

1. Install the libraries:
   `pip install torch transformers sentence-transformers faiss-cpu pillow fastapi uvicorn`
2. Create a folder named `photos` and add your own images.
3. Build the index: `python index_photos.py`
4. Start the app: `uvicorn app:app --reload`
5. Open http://127.0.0.1:8000 in your browser.

## Author

Laxmi Chaurasiya, B.Tech CSE, Lloyd Institute of Engineering and Technology
