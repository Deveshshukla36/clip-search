"""Tests run on a 6-image fake Flickr30k (solid colours) and a fake 3-d 'CLIP'
that maps colour words and pixel colours to the same space, so the whole
API can be exercised without the 4.4 GB dataset or model weights."""
import csv
import io
import json
import zipfile

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import search.api as api
import search.data as data_mod
import search.model as model_mod
from search.index import make_index

COLORS = {"red": (230, 20, 20), "green": (20, 200, 40), "blue": (20, 40, 220)}
FILES = {f"{c}{i}.jpg": c for c in COLORS for i in (1, 2)}


class FakeClip:
    dim = 3

    def __init__(self, *a):
        pass

    @staticmethod
    def _n(x):
        x = np.asarray(x, np.float32); return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def images(self, imgs):
        return self._n([np.asarray(i, np.float32).reshape(-1, 3).mean(0) for i in imgs])

    def texts(self, texts):
        return self._n([next((COLORS[c] for c in COLORS if c in t), (1, 1, 1)) for t in texts])


@pytest.fixture
def world(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "flickr30k-images.zip", "w") as z:
        for f, c in FILES.items():
            b = io.BytesIO(); Image.new("RGB", (32, 24), COLORS[c]).save(b, "JPEG"); z.writestr(f"flickr30k-images/{f}", b.getvalue())
    with open(tmp_path / "flickr_annotations_30k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["raw", "sentids", "split", "filename", "img_id"])
        for i, (fn, c) in enumerate(FILES.items()):
            w.writerow([json.dumps([f"a {c} square"] * 5), "[]", "test" if fn.endswith("1.jpg") else "train", fn, i])
    ds = data_mod.Flickr30k(tmp_path)
    names = ds.select(100)
    emb = FakeClip().images([ds.image(n) for n in names])
    idx = tmp_path / "index"; idx.mkdir()
    np.save(idx / "embeddings.npy", emb); (idx / "ids.json").write_text(json.dumps(names))
    faiss.write_index(make_index(emb), str(idx / "flat.faiss"))
    monkeypatch.setattr(model_mod, "Clip", FakeClip)
    monkeypatch.setattr(api.Engine.__init__, "__defaults__", (idx, "flat"))
    monkeypatch.setattr(data_mod.Flickr30k.__init__, "__defaults__", (tmp_path,))
    monkeypatch.delenv("REDIS_URL", raising=False)
    return ds, names


def test_select_puts_test_split_first(world):
    ds, names = world
    assert [ds.rows[n]["split"] for n in names[:3]] == ["test"] * 3 and len(names) == 6


def test_hnsw_matches_flat_on_small_index(world):
    x = FakeClip().texts(["red", "green", "blue"])
    e = np.random.default_rng(0).normal(size=(200, 3)).astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True)
    assert (make_index(e, "flat").search(x, 1)[1] == make_index(e, "hnsw").search(x, 1)[1]).all()


def test_api(world):
    with TestClient(api.app) as c:
        r = c.get("/search", params={"q": "a RED car", "k": 2}).json()
        assert [x["id"][:3] for x in r["results"]] == ["red", "red"] and not r["cached"]
        assert c.get("/search", params={"q": "a  red car", "k": 2}).json()["cached"]  # normalised key
        b = c.post("/search/batch", json={"queries": ["green", "blue"], "k": 1}).json()["results"]
        assert b[0][0]["id"].startswith("green") and b[1][0]["id"].startswith("blue")
        sim = c.get("/similar/blue1.jpg", params={"k": 1}).json()["results"]
        assert sim[0]["id"] == "blue2.jpg"  # never returns the query image itself
        buf = io.BytesIO(); Image.new("RGB", (8, 8), COLORS["green"]).save(buf, "PNG")
        up = c.post("/search/image", files={"file": ("g.png", buf.getvalue())}).json()["results"]
        assert up[0]["id"].startswith("green")
        assert c.get("/image/red1.jpg").headers["content-type"] == "image/jpeg"
        assert c.get("/captions/red1.jpg").json()["captions"][0] == "a red square"
        assert c.get("/image/nope.jpg").status_code == 404
        assert c.post("/search/image", files={"file": ("x.png", b"not an image")}).status_code == 415
        assert c.get("/stats").json()["images"] == 6
