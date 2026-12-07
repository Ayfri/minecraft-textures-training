"""
API de génération en direct pour le site showcase/ : uv run serve.py, puis cd showcase && bun run dev.

GET /api/generate?name=emerald_sword&seed=0&guidance=3 renvoie 4 variantes "item" et 4 "block" en PNG base64,
les mots inconnus du modèle et le temps de génération.
"""
import base64
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar, override
from urllib.parse import parse_qs, urlparse

import torch

from model import FlowUNet, ModelConfig, Sampler, Vocab
from preview import to_images

PORT = 8765
VARIANTS = 4
KINDS = ("item", "block")

class Generator:
    """Le modèle et son sampler graphé, chargés une fois. Le verrou sérialise les requêtes : le CUDA graph n'a qu'un jeu de buffers."""

    def __init__(self, checkpoint_path: Path):
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.config = ModelConfig(**checkpoint["config"])
        self.vocab = Vocab(checkpoint["words"])
        model = FlowUNet(self.config).cuda().eval()
        model.load_state_dict(checkpoint["ema"])
        self.sampler = Sampler(model, len(KINDS) * VARIANTS)
        self.lock = threading.Lock()

    def __call__(self, name: str, seed: int, guidance: float) -> dict[str, object]:
        words = [w for w in re.split(r"[\s_]+", name.lower()) if w]
        ids = torch.tensor([self.vocab.encode([kind, *words], self.config.text_len) for kind in KINDS for _ in range(VARIANTS)], device="cuda")
        with self.lock:
            start = time.perf_counter()
            images = to_images(self.sampler(ids, guidance, torch.Generator("cuda").manual_seed(seed)))
            elapsed = (time.perf_counter() - start) * 1000

        def encode(index: int) -> str:
            out = io.BytesIO()
            images[index].save(out, "PNG")
            return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()

        return {
            "unknown": [w for w in words if w not in self.vocab.index],
            "ms": round(elapsed, 1),
            **{kind: [encode(k * VARIANTS + v) for v in range(VARIANTS)] for k, kind in enumerate(KINDS)},
        }

class Handler(BaseHTTPRequestHandler):
    generator: ClassVar[Generator]

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/api/generate":
            self.send_error(404)
            return
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        body = json.dumps(self.generator(query.get("name", ""), int(query.get("seed", "0")), float(query.get("guidance", "3")))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Une ligne par frappe noierait le terminal."""

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    Handler.generator = Generator(Path("./output/model.pt"))
    print(f"API prête sur http://127.0.0.1:{PORT}/api/generate?name=emerald_sword")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
