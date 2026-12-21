# clip-search

Search 12,000 Flickr30k photos by describing them ("two kids jumping into a lake
at sunset"), or by dropping in a photo to find similar ones. OpenAI's CLIP maps text
and images into the same 512-dimensional space. Faiss finds the nearest photos, and
FastAPI serves them with Redis caching.

```
indexing (once):  photo ──► CLIP image encoder ──► 512-d vector ──► Faiss index (12,000)
query:            text  ──► CLIP text encoder (micro-batched) ──► Faiss top-k ──► photos
                  photo ──► CLIP image encoder ─────────────────┘
```

## Run

```
pip install torch -r requirements.txt
# put flickr30k-images.zip + flickr_annotations_30k.csv in data/  (Hugging Face: nlphuji/flickr30k, 4.4 GB)
python -m search.index --n 12000        # ~20 min on a 12-core CPU, resumable
uvicorn search.api:app --port 8002      # http://127.0.0.1:8002
```

Images are read straight from the zip, so the 4.4 GB archive is never extracted.
If a `.hf-cache` folder sits next to the project, model weights are cached there,
keeping everything on the same drive.

Docker: build the index on the host first, then `docker compose up --build`. The API and
Redis start, with `./data` mounted read-only.

## API

| Method | Path | What |
|---|---|---|
| GET | `/search?q=...&k=5` | text → photos |
| POST | `/search/batch` | `{"queries": [...], "k": 5}`: many queries, one CLIP pass and one Faiss call |
| POST | `/search/image` | upload a photo → similar photos |
| GET | `/similar/{id}` | photo → similar photos (uses the stored vector, so no model call) |
| GET | `/image/{id}`, `/captions/{id}` | the photo, and its 5 human captions |

## Measured

| What | Result | Command |
|---|---|---|
| Text → image recall@5, Flickr30k 1k test gallery | **83.4%** (R@1 58.8%, R@10 90.1%) | `python -m bench.recall` |
| Image → text recall@5, 5k test captions | **95.0%** (R@1 79.5%, R@10 98.1%) | same |
| Text → image recall@5, searching all 12,000 | 50.3% (harder, and underestimated: many other photos really do match a caption) | same |
| Single user, top-5 | 46 ms p50 cold, 1.2 ms cached | see README notes |
| 100 concurrent, cold | client p50 654 ms, p95 784 ms | `python -m bench.latency --n 100` |
| 100 concurrent, cached | client p50 116 ms, p95 173 ms | same |
| 100 queries in one `/search/batch` call | ~400 ms total (~4 ms per query) | same |
| Indexing | 12,000 images in 20 min (10 img/s, CPU) | `python -m search.index` |

The 1k-gallery numbers match OpenAI's published zero-shot CLIP ViT-B/32 results on
Flickr30k (58.8 / 83.5 / 89.9), which confirms the pipeline is wired correctly. Most of the
"100 concurrent, cold" time is CLIP encoding 100 queries on one CPU. A GPU, or more
replicas, would cut it roughly in proportion.

## Layout

```
search/  data.py (zip reader), model.py (CLIP), index.py (embed + Faiss), api.py
bench/   recall.py, latency.py
web/     gallery UI
tests/   pytest (fake 6-image dataset + fake CLIP, no downloads needed)
```

Full write-up (design, problems faced, improvements): [docs/CLIP Multi-Modal Search.pdf](docs/CLIP%20Multi-Modal%20Search.pdf)
