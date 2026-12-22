"""Retrieval accuracy on the Flickr30k 1k test split (Karpathy split).

Text -> image: each of the 5,000 test captions must find its own photo.
  - "1k gallery": searched among the 1,000 test photos (the standard protocol,
    comparable to published CLIP numbers)
  - "full index": searched among every indexed photo (harder, and closer to
    how the app is actually used)
Image -> text: each test photo must find one of its 5 captions among 5,000.
"""
import json
import time

import faiss
import numpy as np

from search.data import Flickr30k
from search.index import OUT
from search.model import Clip


def recall(idx, queries, truth, ks=(1, 5, 10)):
    _, I = idx.search(queries, max(ks))
    hits = np.array([[t in set(row[:k]) for k in ks] for row, t in zip(I.tolist(), truth)])
    return dict(zip(ks, hits.mean(0)))


def main():
    ds, clip = Flickr30k(), Clip()  # CLIP_BACKEND=torch|onnx (default onnx, as served)
    ids = json.loads((OUT / "ids.json").read_text())
    emb = np.load(OUT / "embeddings.npy")
    pos = {n: i for i, n in enumerate(ids)}
    test = [n for n in ids if ds.rows[n]["split"] == "test"]
    caps, owner = [], []
    for n in test:
        for c in ds.rows[n]["captions"]:
            caps.append(c); owner.append(n)

    t = time.time()
    txt = np.concatenate([clip.texts(caps[i:i + 256]) for i in range(0, len(caps), 256)])
    print(f"{len(test)} test images, {len(caps)} captions, text encoded in {time.time() - t:.0f}s\n")

    def flat(x):
        f = faiss.IndexFlatIP(x.shape[1]); f.add(x); return f

    gal = emb[[pos[n] for n in test]]
    tpos = {n: i for i, n in enumerate(test)}
    rows = [
        ("text->image, 1k gallery", recall(flat(gal), txt, [tpos[o] for o in owner])),
        (f"text->image, full {len(ids):,}", recall(flat(emb), txt, [pos[o] for o in owner])),
    ]
    # image -> text: correct if any of the image's 5 captions is in the top k
    _, I = flat(txt).search(gal, 10)
    own = np.array([tpos[o] for o in owner])
    i2t = {k: float(np.mean([(own[row[:k]] == qi).any() for qi, row in enumerate(I)])) for k in (1, 5, 10)}
    rows.append(("image->text, 5k captions", i2t))

    print(f"{'task':28s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s}")
    for name, r in rows:
        print(f"{name:28s} {r[1]:6.1%} {r[5]:6.1%} {r[10]:6.1%}")


if __name__ == "__main__":
    main()
