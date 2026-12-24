"""Flickr30k access straight from the zip, never extracted.

Local: data/flickr30k-images.zip on disk.
Remote (REMOTE_DATA=1, or no local zip): the same zip on the Hugging Face Hub,
read with HTTP range requests, so a server can show any of the photos without
downloading or storing the 4.4 GB archive."""
import csv
import io
import json
import os
import threading
import re
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))


HF_REPO = "nlphuji/flickr30k"
ZIP_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/flickr30k-images.zip"
ZIPMAP = Path(os.getenv("INDEX_DIR", ROOT / "index")) / "zipmap.json"


def write_zipmap(names, zip_path=DATA / "flickr30k-images.zip", out=ZIPMAP):
    """Record where each indexed photo's bytes sit inside the zip, so a server can
    fetch one photo from the remote copy with a single HTTP range request instead
    of first downloading the zip's 2.5 MB table of contents."""
    import struct
    want, out_map = set(names), {}
    with zipfile.ZipFile(zip_path) as z, open(zip_path, "rb") as f:
        for info in z.infolist():
            name = Path(info.filename).name
            if name in want and not info.filename.startswith("__MACOSX"):
                f.seek(info.header_offset)
                n, extra = struct.unpack("<26xHH", f.read(30))  # local header: name and extra lengths
                out_map[name] = [info.header_offset + 30 + n + extra, info.compress_size, info.compress_type]
    out.write_text(json.dumps({"zip_size": Path(zip_path).stat().st_size, "files": out_map}))
    return out_map


class Flickr30k:
    def __init__(self, data=DATA, remote=None):
        self.zip_path = Path(data) / "flickr30k-images.zip"
        self.remote = os.getenv("REMOTE_DATA") == "1" if remote is None else remote
        self.remote = self.remote or not self.zip_path.exists()
        csv_path = Path(data) / "flickr_annotations_30k.csv"
        if self.remote:
            import httpx
            from huggingface_hub import hf_hub_download
            csv_path = hf_hub_download(HF_REPO, "flickr_annotations_30k.csv", repo_type="dataset")
            self.zipmap = json.loads(ZIPMAP.read_text())["files"]
            self.members = {n: n for n in self.zipmap}
            # one pooled HTTP/1.1 client shared by all threads; the Hub redirects to a CDN
            self.http = httpx.Client(follow_redirects=True, timeout=30,
                                     limits=httpx.Limits(max_connections=16, max_keepalive_connections=16))
            self._cdn, self._cdn_exp, self._lock = None, 0.0, threading.Lock()
            # photos fetched once are kept on local disk (capped), so each costs one download
            self.cache_dir = Path(os.getenv("PHOTO_CACHE", Path(tempfile.gettempdir()) / "clip-photos"))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_max = int(os.getenv("PHOTO_CACHE_MAX", 3000))  # ~450 MB
        self.rows = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if self.remote and r["filename"] not in self.members:
                    continue  # remote mode only serves the indexed photos
                self.rows[r["filename"]] = {"captions": json.loads(r["raw"]), "split": r["split"]}
        self._local = threading.local()
        if not self.remote:
            z = self._zip()
            self.members = {Path(n).name: n for n in z.namelist()
                            if n.lower().endswith(".jpg") and not n.startswith("__MACOSX")}

    def _zip(self):  # ZipFile isn't safe to share across threads; one handle per thread
        if not hasattr(self._local, "z"):
            self._local.z = zipfile.ZipFile(self.zip_path)
        return self._local.z

    def bytes(self, name):
        if not self.remote:
            return self._zip().read(self.members[name])
        hit = self.cache_dir / name
        try:
            return hit.read_bytes()
        except OSError:  # not cached yet (or evicted a moment ago)
            pass
        start, size, method = self.zipmap[name]
        rng = {"Range": f"bytes={start}-{start + size - 1}"}
        r = self.http.get(self._cdn_url(), headers=rng)
        if r.status_code in (401, 403):  # signed CDN URL expired early: resolve again
            r = self.http.get(self._cdn_url(refresh=True), headers=rng)
        r.raise_for_status()
        data = r.content
        data = zlib.decompress(data, -15) if method == zipfile.ZIP_DEFLATED else data
        self._store(hit, data)
        return data

    def _cdn_url(self, refresh=False):
        """The Hub answers with a redirect to a signed CDN URL valid for hours;
        resolving it once instead of per photo saves a round trip each time."""
        with self._lock:
            if refresh or not self._cdn or time.time() > self._cdn_exp - 300:
                loc = self.http.head(ZIP_URL, follow_redirects=False).headers.get("location", ZIP_URL)
                exp = re.search(r"Expires=(\d+)", loc)
                self._cdn, self._cdn_exp = loc, float(exp.group(1)) if exp else time.time() + 600
            return self._cdn

    def _store(self, path, data):
        # unique temp name per thread, then an atomic rename: concurrent requests for
        # the same photo never see half a file. Cache errors never fail a request.
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.part")
        try:
            tmp.write_bytes(data)
            tmp.replace(path)
        except OSError:
            tmp.unlink(missing_ok=True)
            return
        self.trim()

    def trim(self):
        """Evict the oldest cached photos beyond cache_max. The cap is soft: on
        Windows a photo being read can't be deleted, so it goes on the next pass."""
        with self._lock:
            files = list(self.cache_dir.glob("*.jpg"))
            if len(files) > self.cache_max:
                files.sort(key=lambda f: f.stat().st_mtime if f.exists() else 0)
                for f in files[: len(files) - self.cache_max]:
                    try:
                        f.unlink(missing_ok=True)
                    except OSError:
                        pass

    def warm(self, names, workers=8):
        """Fetch photos ahead of time (e.g. the results of the example searches)."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda n: self.bytes(n) if self.remote else None, names))

    def image(self, name):
        return Image.open(io.BytesIO(self.bytes(name))).convert("RGB")

    def select(self, n=12000):
        """Deterministic subset: the whole 1k Karpathy test split plus the first
        train images by filename, so the benchmark split is always indexed."""
        test = sorted(f for f, r in self.rows.items() if r["split"] == "test" and f in self.members)
        rest = sorted(f for f, r in self.rows.items() if r["split"] != "test" and f in self.members)
        return test + rest[: max(0, n - len(test))]

