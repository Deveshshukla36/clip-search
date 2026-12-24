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
    monkeypatch.setattr(data_mod.Flickr30k.__init__, "__defaults__", (tmp_path, False))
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


class FakeCDN:
    """Stands in for httpx.Client: the Hub redirects to a signed URL, and range
    requests are served from the local test zip. Expires the URL once on demand."""

    def __init__(self, zip_path):
        self.blob, self.gets, self.heads, self.expire_next = zip_path.read_bytes(), 0, 0, False

    def head(self, url, follow_redirects=False):
        self.heads += 1
        return type("R", (), {"headers": {"location": f"https://cdn.test/zip?Expires=9999999999&v={self.heads}"}})()

    def get(self, url, headers):
        self.gets += 1
        a, b = map(int, headers["Range"][6:].split("-"))
        code = 403 if self.expire_next else 206
        self.expire_next = False
        r = type("R", (), {"status_code": code, "content": self.blob[a:b + 1]})()
        r.raise_for_status = lambda: None
        return r


def test_remote_reads_match_local_and_are_cached(world, tmp_path, monkeypatch):
    ds, names = world
    zmap = data_mod.write_zipmap(names, tmp_path / "flickr30k-images.zip", tmp_path / "zipmap.json")
    assert set(zmap) == set(names)
    monkeypatch.setattr(data_mod, "ZIPMAP", tmp_path / "zipmap.json")
    monkeypatch.setenv("PHOTO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PHOTO_CACHE_MAX", "4")
    import huggingface_hub, httpx
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: tmp_path / "flickr_annotations_30k.csv")
    cdn = FakeCDN(tmp_path / "flickr30k-images.zip")
    monkeypatch.setattr(httpx, "Client", lambda **k: cdn)
    rd = data_mod.Flickr30k(tmp_path, remote=True)
    assert set(rd.members) == set(names) and len(rd.rows) == 6
    assert rd.bytes(names[0]) == ds.bytes(names[0])
    assert rd.bytes(names[0]) == ds.bytes(names[0]) and cdn.gets == 1  # second read from disk cache
    cdn.expire_next = True
    assert rd.bytes(names[1]) == ds.bytes(names[1]) and cdn.heads == 2  # 403 -> URL resolved again
    rd.warm(names)  # 8 threads at once: the cap may lag by a file while photos are being read
    rd.trim()
    assert len(list((tmp_path / "cache").glob("*.jpg"))) == 4  # oldest evicted once reads finish


def test_text_only_mode_hides_upload(world, monkeypatch):
    class TextOnly(FakeClip):
        vision = None

    monkeypatch.setattr(model_mod, "Clip", TextOnly)
    with TestClient(api.app) as c:
        assert c.get("/stats").json()["image_upload"] is False
        buf = io.BytesIO(); Image.new("RGB", (8, 8)).save(buf, "PNG")
        assert c.post("/search/image", files={"file": ("g.png", buf.getvalue())}).status_code == 503


def test_onnx_clip_pads_with_eot_and_preprocesses(monkeypatch):
    import sys, types
    seen = {}

    class Enc:
        def __init__(self, n):
            self.ids = [49406] + [7] * n + [49407]

    class Tok:
        @staticmethod
        def from_file(path):
            return Tok()

        def enable_truncation(self, n):
            seen["trunc"] = n

        def encode_batch(self, texts):
            return [Enc(len(t)) for t in texts]

    class Sess:
        def __init__(self, path, so, providers):
            self.path = path

        def run(self, _, feed):
            x = next(iter(feed.values()))
            seen[self.path] = x
            return [np.ones((len(x), 512), np.float16)]

    class SO:
        pass

    ort = types.SimpleNamespace(SessionOptions=SO, InferenceSession=Sess,
                                GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_BASIC=1))
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=Tok))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, f: f)
    c = model_mod.OnnxClip(vision=True)
    v = c.texts(["ab", "abcd"])
    ids = seen["onnx/text_model_q4f16.onnx"]
    assert ids.shape == (2, 6) and (ids[0, -2:] == 49407).all() and seen["trunc"] == 77
    assert v.dtype == np.float32 and np.allclose(np.linalg.norm(v, axis=1), 1)
    px = seen.setdefault("x", None) or c.images([Image.new("RGB", (300, 200), (255, 0, 0))])
    assert seen["onnx/vision_model_fp16.onnx"].shape == (1, 3, 224, 224)
    assert model_mod.OnnxClip.__name__ == type(model_mod.Clip("onnx")).__name__
    with pytest.raises(RuntimeError):
        model_mod.OnnxClip(vision=False).images([Image.new("RGB", (8, 8))])
