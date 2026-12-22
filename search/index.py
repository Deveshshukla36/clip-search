"""Embed images with CLIP and build a Faiss index.

    python -m search.index --n 12000 [--kind flat|hnsw]

JPEG decoding and resizing run in a thread pool so the CPU isn't idle between
model batches. Embeddings are saved too, so the index can be rebuilt with a
different Faiss type without re-running CLIP.
"""
import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np

from .data import DATA, Flickr30k, write_zipmap

OUT = Path(os.getenv("INDEX_DIR", Path(__file__).parent.parent / "index"))


def make_index(emb, kind="flat"):
    d = emb.shape[1]
    if kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efSearch = 64
    else:
        idx = faiss.IndexFlatIP(d)  # vectors are L2-normalised, so inner product = cosine
    idx.add(emb)
    return idx


def build(n=12000, batch=64, kind="flat", out=OUT):
    from .model import Clip
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ds, clip = Flickr30k(), Clip("torch")  # index with full precision
    names = ds.select(n)
    emb = np.zeros((len(names), clip.dim), np.float32)
    ckpt, start = out / "partial.npz", 0
    if ckpt.exists():  # resume after a crash instead of re-embedding everything
        z = np.load(ckpt, allow_pickle=False)
        if list(z["names"]) == names:
            start = int(z["done"]); emb[:start] = z["emb"][:start]
            print(f"resuming at {start}", flush=True)
    t0 = time.time()
    batches = [names[i:i + batch] for i in range(start, len(names), batch)]
    load = lambda b: [ds.image(f) for f in b]
    with ThreadPoolExecutor(6) as pool:
        # decode at most 4 batches ahead of the model; pool.map would queue all of
        # them at once and hold every decoded photo in RAM (~7 GB for 12k)
        ahead = deque(pool.submit(load, b) for b in batches[:4])
        for bi in range(len(batches)):
            imgs = ahead.popleft().result()
            if bi + 4 < len(batches):
                ahead.append(pool.submit(load, batches[bi + 4]))
            lo = start + bi * batch
            emb[lo: lo + len(imgs)] = clip.images(imgs)
            done = lo + len(imgs)
            if bi % 20 == 0 or done == len(names):
                np.savez(ckpt, emb=emb, done=done, names=np.array(names))
                print(f"{done:>6}/{len(names)}  {(done - start) / (time.time() - t0):.1f} img/s", flush=True)
    np.save(out / "embeddings.npy", emb)
    (out / "ids.json").write_text(json.dumps(names))
    faiss.write_index(make_index(emb, kind), str(out / f"{kind}.faiss"))
    write_zipmap(names, ds.zip_path, out / "zipmap.json")  # lets servers stream photos remotely
    ckpt.unlink(missing_ok=True)
    print(f"indexed {len(names)} images in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--kind", default="flat", choices=["flat", "hnsw"])
    a = ap.parse_args()
    build(a.n, a.batch, a.kind)
