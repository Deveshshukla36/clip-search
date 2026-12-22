"""CLIP ViT-B/32 encoders.

Two interchangeable backends with the same interface (images(), texts(), dim):
  onnx  (default) ONNX exports of the same model, no PyTorch, so the service fits
        a free 512 MB host. Text tower: 4-bit block-quantised (q4f16, ~100 MB),
        recall@5 83.9% vs 83.4% for full precision. Image tower: fp16 (cosine
        >= 0.997 vs PyTorch), optional (CLIP_VISION=0) as it adds ~170 MB.
        Tried and rejected: int8 text (cosine 0.73-0.84, recall@5 fell to 71%)
        and fp16 text (exact, but each query briefly casts all weights: +200 MB).
  torch Hugging Face transformers, full precision. Used to build the index.
"""
import os
from pathlib import Path

# keep model downloads on the same drive as the project
_cache = Path(__file__).resolve().parents[2] / ".hf-cache"
if _cache.exists():
    os.environ.setdefault("HF_HOME", str(_cache))

import numpy as np

NAME = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
ONNX_REPO = os.getenv("CLIP_ONNX_REPO", "Xenova/clip-vit-base-patch32")
TEXT_PRECISION = os.getenv("CLIP_TEXT_PRECISION", "q4f16")  # q4f16 | fp16 | quantized | "" (fp32)
VISION_PRECISION = os.getenv("CLIP_VISION_PRECISION", "fp16")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def _l2(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def preprocess(img, size=224):
    """CLIP's preprocessing: bicubic resize of the short side, centre crop, normalise."""
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    a = np.asarray(img.crop((l, t, l + size, t + size)), np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


class OnnxClip:
    dim = 512
    EOT = 49407  # <|endoftext|>: CLIP pools the text at its first occurrence, so padding with it is safe

    def __init__(self, repo=ONNX_REPO, vision=os.getenv("CLIP_VISION", "1") == "1"):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        def session(kind, precision):
            so = ort.SessionOptions()
            so.enable_cpu_mem_arena = False  # keeps peak memory near the model size
            # fp16 graphs: BASIC, because full optimisation folds the fp16 weights into
            # fp32 copies (nearly double the memory)
            if precision == "fp16":
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            so.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS", 0) or 0)
            so.log_severity_level = 3
            f = f"onnx/{kind}_model{'_' + precision if precision else ''}.onnx"
            return ort.InferenceSession(hf_hub_download(repo, f), so, providers=["CPUExecutionProvider"])

        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tok.enable_truncation(77)
        self.text = session("text", TEXT_PRECISION)
        # image-to-image upload search needs the vision tower too; /similar does not
        self.vision = session("vision", VISION_PRECISION) if vision else None

    def texts(self, texts):
        enc = self.tok.encode_batch(list(texts))
        n = max(len(e.ids) for e in enc)
        ids = np.full((len(enc), n), self.EOT, np.int64)
        for i, e in enumerate(enc):
            ids[i, :len(e.ids)] = e.ids
        return _l2(self.text.run(None, {"input_ids": ids})[0])  # _l2 also casts fp16 -> fp32

    def images(self, imgs):
        if self.vision is None:
            raise RuntimeError("image encoder disabled (CLIP_VISION=0)")
        px = np.stack([preprocess(im) for im in imgs])
        return _l2(self.vision.run(None, {"pixel_values": px})[0])


class TorchClip:
    def __init__(self, name=NAME):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        torch.set_num_threads(int(os.getenv("TORCH_THREADS", os.cpu_count() or 4)))
        self.model = CLIPModel.from_pretrained(name).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.dim = self.model.config.projection_dim

    def _norm(self, t):
        t = t if isinstance(t, self.torch.Tensor) else t.pooler_output
        return _l2(t.numpy())

    def images(self, imgs):
        with self.torch.inference_mode():
            px = self.proc(images=imgs, return_tensors="pt")["pixel_values"]
            return self._norm(self.model.get_image_features(pixel_values=px))

    def texts(self, texts):
        with self.torch.inference_mode():
            tok = self.proc(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
            return self._norm(self.model.get_text_features(**tok))


def Clip(backend=None):
    backend = backend or os.getenv("CLIP_BACKEND", "onnx")
    return TorchClip() if backend == "torch" else OnnxClip()
