import asyncio
import hashlib
import io
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import ORJSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .data import Flickr30k
from .index import OUT, make_index

ROOT = Path(__file__).parent.parent
S = {}


class Batcher:
    """Groups text queries arriving within a few ms into one CLIP forward pass."""

    def __init__(self, fn, max_batch=64, wait_ms=4):
        self.fn, self.max, self.wait = fn, max_batch, wait_ms / 1000
        self.q = asyncio.Queue()
        self.task = asyncio.create_task(self._run())

    async def __call__(self, item):
        fut = asyncio.get_running_loop().create_future()
        await self.q.put((item, fut))
        return await fut

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self.q.get()]
            end = loop.time() + self.wait
            while len(batch) < self.max:
                try:
                    batch.append(await asyncio.wait_for(self.q.get(), end - loop.time()))
                except (asyncio.TimeoutError, ValueError):
                    break
            try:
                out = await asyncio.to_thread(self.fn, [x for x, _ in batch])
                for (_, f), v in zip(batch, out):
                    f.set_result(v)
            except Exception as e:
                for _, f in batch:
                    f.set_exception(e)


class Cache:
    """Redis if REDIS_URL is set, otherwise a bounded dict."""

    def __init__(self, ttl=3600):
        self.ttl, self.mem, self.r = ttl, {}, None
        if url := os.getenv("REDIS_URL"):
            import redis.asyncio as redis
            self.r = redis.from_url(url)

    async def get(self, k):
        if self.r:
            v = await self.r.get(k)
            return json.loads(v) if v else None
        return self.mem.get(k)

    async def set(self, k, v):
        if self.r:
            await self.r.set(k, json.dumps(v), ex=self.ttl)
        else:
            if len(self.mem) > 10000:
                self.mem.pop(next(iter(self.mem)))
            self.mem[k] = v


class Engine:
    def __init__(self, clip, index_dir=OUT, kind=os.getenv("INDEX_KIND", "flat")):
        index_dir = Path(index_dir)
        self.clip = clip
        self.ids = json.loads((index_dir / "ids.json").read_text())
        self.pos = {n: i for i, n in enumerate(self.ids)}
        self.emb = np.load(index_dir / "embeddings.npy")
        f = index_dir / f"{kind}.faiss"
        # only the raw vectors ship with the repo; the Faiss file is rebuilt in ~1 s if absent
        self.index = faiss.read_index(str(f)) if f.exists() else make_index(self.emb, kind)
        self.kind = kind

    def knn(self, vecs, k):
        scores, idx = self.index.search(np.ascontiguousarray(vecs, np.float32), k)
        return [[{"id": self.ids[i], "score": round(float(s), 4)} for s, i in zip(sr, ir) if i >= 0]
                for sr, ir in zip(scores, idx)]


@asynccontextmanager
async def lifespan(app):
    from .model import Clip
    clip = await asyncio.to_thread(Clip)
    S["engine"] = Engine(clip)
    S["data"] = await asyncio.to_thread(Flickr30k)
    S["text"] = Batcher(clip.texts)
    S["cache"] = Cache()
    if S["data"].remote:  # pre-fetch the photos the example chips show, in the background
        asyncio.get_running_loop().run_in_executor(None, warm_examples)
    yield


def warm_examples(k=24):
    html = (Path(__file__).parent.parent / "web" / "index.html").read_text(encoding="utf-8")
    ideas = json.loads(re.search(r"const IDEAS = (\[.*?\]);", html, re.S).group(1))
    vecs = S["engine"].clip.texts([" ".join(q.lower().split()) for q in ideas])
    names = [r["id"] for res in S["engine"].knn(vecs, k) for r in res]
    S["data"].warm(dict.fromkeys(names))


app = FastAPI(title="CLIP search", lifespan=lifespan, default_response_class=ORJSONResponse)


def ckey(*parts):
    return "clip:" + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()


async def text_search(q, k):
    norm = " ".join(q.lower().split())
    key = ckey("t", norm, k)
    if hit := await S["cache"].get(key):
        return hit, True
    vec = await S["text"](norm)
    res = S["engine"].knn(vec[None], k)[0]
    await S["cache"].set(key, res)
    return res, False


@app.get("/search")
async def search(q: str = Query(min_length=1, max_length=300), k: int = Query(5, ge=1, le=100)):
    t = time.perf_counter()
    res, cached = await text_search(q, k)
    return ORJSONResponse({"query": q, "results": res, "cached": cached, "ms": round((time.perf_counter() - t) * 1000, 1)})


class Batch(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=256)
    k: int = Field(5, ge=1, le=100)


@app.post("/search/batch")
async def search_batch(b: Batch):
    """Many queries in one request: one CLIP pass and one Faiss call for all of them."""
    t = time.perf_counter()
    vecs = await asyncio.to_thread(S["engine"].clip.texts, [" ".join(q.lower().split()) for q in b.queries])
    res = S["engine"].knn(vecs, b.k)
    return ORJSONResponse({"results": res, "ms": round((time.perf_counter() - t) * 1000, 1)})


@app.get("/similar/{name}")
async def similar(name: str, k: int = Query(12, ge=1, le=100)):
    e = S["engine"]
    if name not in e.pos:
        raise HTTPException(404, "not in index")
    res = e.knn(e.emb[e.pos[name]][None], k + 1)[0]
    return ORJSONResponse({"results": [r for r in res if r["id"] != name][:k]})


@app.post("/search/image")
async def search_image(file: UploadFile = File(...), k: int = 12):
    if not image_upload():
        raise HTTPException(503, "image search is off on this server (CLIP_VISION=0)")
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(415, "not an image")
    t = time.perf_counter()
    vec = await asyncio.to_thread(S["engine"].clip.images, [img])
    return ORJSONResponse({"results": S["engine"].knn(vec, k)[0], "ms": round((time.perf_counter() - t) * 1000, 1)})


@app.get("/image/{name}")
async def image(name: str):
    if name not in S["engine"].pos:
        raise HTTPException(404)
    data = await asyncio.to_thread(S["data"].bytes, name)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/captions/{name}")
def captions(name: str):
    row = S["data"].rows.get(name)
    if not row:
        raise HTTPException(404)
    return row


@app.get("/stats")
def stats():
    e = S["engine"]
    return {"images": len(e.ids), "dim": int(e.emb.shape[1]), "index": e.kind,
            "cache": "redis" if S["cache"].r else "memory", "image_upload": image_upload()}


def image_upload():
    """Free 512 MB hosts run text-only (CLIP_VISION=0); 'similar' still works from stored vectors."""
    return getattr(S["engine"].clip, "vision", True) is not None


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
