"""Flickr30k access straight from the downloaded zip (no extraction, so the
4.4 GB archive isn't duplicated on disk)."""
import csv
import io
import json
import os
import threading
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent.parent
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))


class Flickr30k:
    def __init__(self, data=DATA):
        self.zip_path = Path(data) / "flickr30k-images.zip"
        self.rows = {}
        with open(Path(data) / "flickr_annotations_30k.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.rows[r["filename"]] = {"captions": json.loads(r["raw"]), "split": r["split"]}
        self._local = threading.local()
        with zipfile.ZipFile(self.zip_path) as z:
            self.members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}

    def _zip(self):  # ZipFile isn't safe to share across threads; one handle per thread
        if not hasattr(self._local, "z"):
            self._local.z = zipfile.ZipFile(self.zip_path)
        return self._local.z

    def bytes(self, name):
        return self._zip().read(self.members[name])

    def image(self, name):
        return Image.open(io.BytesIO(self.bytes(name))).convert("RGB")

    def select(self, n=12000):
        """Deterministic subset: the whole 1k Karpathy test split plus the first
        train images by filename, so the benchmark split is always indexed."""
        test = sorted(f for f, r in self.rows.items() if r["split"] == "test" and f in self.members)
        rest = sorted(f for f, r in self.rows.items() if r["split"] != "test" and f in self.members)
        return test + rest[: max(0, n - len(test))]


def fetch_dataset(data=DATA):
    """Download Flickr30k from the Hugging Face Hub if it isn't there yet (used on
    hosted demos, where the photos are fetched rather than redistributed)."""
    data = Path(data)
    if (data / "flickr30k-images.zip").exists():
        return
    from huggingface_hub import hf_hub_download
    for f in ("flickr_annotations_30k.csv", "flickr30k-images.zip"):
        hf_hub_download("nlphuji/flickr30k", f, repo_type="dataset", local_dir=data)
