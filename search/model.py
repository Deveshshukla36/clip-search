import os
from pathlib import Path

# keep model downloads on the same drive as the project
_cache = Path(__file__).resolve().parents[2] / ".hf-cache"
if _cache.exists():
    os.environ.setdefault("HF_HOME", str(_cache))

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")


class Clip:
    def __init__(self, name=NAME):
        torch.set_num_threads(int(os.getenv("TORCH_THREADS", os.cpu_count() or 4)))
        self.model = CLIPModel.from_pretrained(name).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.dim = self.model.config.projection_dim

    @staticmethod
    def _norm(t):
        t = t if isinstance(t, torch.Tensor) else t.pooler_output
        return torch.nn.functional.normalize(t, dim=-1).numpy().astype(np.float32)

    @torch.inference_mode()
    def images(self, imgs):
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"]
        return self._norm(self.model.get_image_features(pixel_values=px))

    @torch.inference_mode()
    def texts(self, texts):
        tok = self.proc(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
        return self._norm(self.model.get_text_features(**tok))
