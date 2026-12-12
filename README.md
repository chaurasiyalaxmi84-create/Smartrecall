# SmartRecall

A memory-based fuzzy search system for personal photo collections using Vision-Language Models.

Instead of searching photos with exact keywords, you describe them the way you remember them (for example, "a happy day outdoors") and SmartRecall finds the best matches.
![SmartRecall search results](ss7.png)





![SmartRecall screenshot](ss8.png)



## How it works

1. CLIP/BLIP (via Hugging Face) generates a description for each photo.
2. Photos and search queries are embedded into the same vector space.
3. FAISS finds the closest photos using cosine similarity.
4. Hybrid search combines keyword matching with CLIP search.
5. Mood labels let you filter photos by mood.


 ## Results

Evaluated on my test queries (`queries.json`):

| Method | P@5 | R@10 | MRR | ms/query |
|---|---|---|---|---|
| Keyword | 0.20 | 0.74 | 0.68 | 0.0 |
| CLIP only | 0.31 | 0.97 | 0.96 | 46.5 |
| Hybrid | 0.33 | 0.97 | 0.94 | 53.5 |

CLIP-based search found the right photo in the top 10 results 97% of the time, compared with 74% for keyword search. Hybrid gave the highest precision at 5 results.  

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
