# clip-search

**Live demo:** https://clip-search.onrender.com — text search and "more like this" over all 12,000 photos. Free hosting: the first visit after 15 idle minutes takes about a minute to wake up.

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

The index (12k CLIP vectors) ships in `index/`, so it can run without the dataset:

```
pip install -r requirements.txt         # no PyTorch needed to serve
uvicorn search.api:app --port 8002      # http://127.0.0.1:8002
```

With no local dataset, photos stream from the Hugging Face copy of the Flickr30k zip
(see *Hosting* below). For the full local setup:

```
# data/: flickr30k-images.zip + flickr_annotations_30k.csv  (Hugging Face: nlphuji/flickr30k, 4.4 GB)
pip install -r requirements-index.txt   # adds PyTorch + transformers
python -m search.index --n 12000        # ~20 min on a 12-core CPU, resumable
docker compose up --build               # API + Redis, ./data mounted read-only, image upload on
```

Images are read straight from the zip, so the 4.4 GB archive is never extracted.

## Hosting on 512 MB (Render free tier)

The Docker image's defaults fit a free 512 MB instance (`render.yaml`):

- **No PyTorch.** Queries are encoded by ONNX exports of the same CLIP. The text tower is
  4-bit block-quantised (q4f16, ~100 MB) with no accuracy loss (table below). The fp16 image
  tower is optional (`CLIP_VISION=0` on free hosts): "more like this" still works from the
  stored vectors, and only uploading your own photo is turned off.
- **No dataset download.** `index/zipmap.json` records where each indexed photo sits in
  the Flickr30k zip, so the server fetches one photo with one HTTP range request to the
  Hub's CDN. Photos are then cached on disk (capped), and the example searches are
  pre-fetched at startup.
- Measured peak memory: **286 MB** (against 896 MB with PyTorch and both towers).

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
| Text → image recall@5, Flickr30k 1k test gallery | **83.4%** (R@1 58.8%, R@10 90.1%) | `CLIP_BACKEND=torch python -m bench.recall` |
| Same, as served (4-bit ONNX text encoder) | **83.9%** (R@1 58.6%, R@10 90.2%) | `python -m bench.recall` |
| Image → text recall@5, 5k test captions | **95.0%** full precision, 94.5% as served | same |
| Text → image recall@5, searching all 12,000 | 50.3% (harder, and underestimated: many other photos really do match a caption) | same |
| Single user, top-5 (ONNX, as served) | 30 ms p50 cold, 1.4 ms cached (PyTorch: 46 ms) | 20 sequential queries |
| 100 concurrent, cold | client p50 587 ms, p95 671 ms | `python -m bench.latency --n 100` |
| 100 concurrent, cached | client p50 135 ms, p95 209 ms | same |
| 100 queries in one `/search/batch` call | ~410 ms total (~4 ms per query) | same |
| Indexing | 12,000 images in 20 min (10 img/s, CPU) | `python -m search.index` |
| Rejected: int8 ONNX text encoder | recall@5 fell to 71.3% (vectors only 0.73–0.84 cosine to PyTorch) | `CLIP_TEXT_PRECISION=quantized python -m bench.recall` |

The 1k-gallery numbers match OpenAI's published zero-shot CLIP ViT-B/32 results on
Flickr30k (58.8 / 83.5 / 89.9), which confirms the pipeline is wired correctly. All latency figures are on a 12-core laptop; a free host's ~0.1 CPU is far slower. Most of the
"100 concurrent, cold" time is CLIP encoding 100 queries on one CPU. A GPU, or more
replicas, would cut it roughly in proportion.

## Layout

```
search/  data.py (local or remote zip reader), model.py (CLIP: ONNX or PyTorch), index.py (embed + Faiss), api.py
index/   embeddings.npy, ids.json, zipmap.json (photo byte offsets in the zip)
bench/   recall.py, latency.py
web/     gallery UI
tests/   pytest (fake 6-image dataset, fake CLIP and fake CDN, no downloads needed)
```

Full write-up (design, problems faced, improvements): [docs/CLIP Multi-Modal Search.pdf](docs/CLIP%20Multi-Modal%20Search.pdf)
