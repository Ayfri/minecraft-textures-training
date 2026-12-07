import math
from itertools import pairwise
from pathlib import Path
from typing import cast, override

import torch
import torch.nn.functional as F
from model2vec import StaticModel
from pydantic import BaseModel
from torch import Tensor, nn

PAD, UNK = 0, 1
SAMPLING_STEPS = 16
GUIDANCE_INTERVAL = (0.2, 0.8)

class ModelConfig(BaseModel):
    vocab_size: int
    text_len: int
    size: int = 16
    # RGB + alpha : la transparence des items est apprise directement au lieu d'être composée sur un fond blanc.
    image_channels: int = 4
    channels: int = 64
    mults: tuple[int, ...] = (1, 2, 4)
    blocks_per_level: int = 2
    heads: int = 4
    text_dim: int = 256
    text_layers: int = 2
    # Pas d'attention à pleine résolution : 256 pixels de self-attention coûtent le plus cher pour un gain visuel quasi nul sur 16x16.
    attention_from_level: int = 1
    # Vecteurs de mots figés (Model2Vec) : potion-base-32M découpe un mot inconnu en sous-mots ("netherite" = nether + ite) au lieu d'un [UNK]
    # commun (217 des 2014 mots du dataset pour M2V_base_glove), et place mieux les mots seuls que blink-8M, fait pour la recherche
    # ("katana" près de sword/weapon/blade, contre knife/spear/kapok, voisins comparés à la main pour 5 mots absents du dataset).
    word_vectors: str = "minishlab/potion-base-32M"
    vector_dim: int = 512

class Vocab:
    """
    Vocabulaire de mots : "diamond_sword" dans le dossier "item" devient ["item", "diamond", "sword"]. L'id 0 est le padding, aussi utilisé
    comme condition nulle, l'id 1 tout mot absent de l'entraînement. Chaque mot porte aussi son vecteur figé : un mot inconnu ("katana")
    garde un sens proche de ses voisins ("sword") au lieu d'être ignoré.
    """

    def __init__(self, words: list[str], vectors: str):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.static = StaticModel.from_pretrained(vectors)

    @classmethod
    def build(cls, texts: list[list[str]], vectors: str) -> "Vocab":
        return cls(["<pad>", "<unk>", *sorted({w for t in texts for w in t})], vectors)

    @staticmethod
    def split(kind: str, name: str) -> list[str]:
        return [kind, *name.lower().split("_")]

    def table(self) -> Tensor:
        """Le vecteur de chaque mot du vocabulaire, à zéro pour le padding et l'inconnu."""
        vectors = torch.from_numpy(self.static.encode(self.words))
        vectors[[PAD, UNK]] = 0
        return vectors

    def encode(self, texts: list[list[str]], length: int, device: torch.device | str = "cuda") -> tuple[Tensor, Tensor]:
        """Ids et vecteurs de chaque texte, tronqués ou complétés à `length` mots."""
        texts = [t[:length] for t in texts]
        ids = torch.tensor([[self.index.get(w, UNK) for w in t] + [PAD] * (length - len(t)) for t in texts])
        vectors = torch.zeros(len(texts), length, self.static.dim)
        rows, cols = zip(*[(i, j) for i, t in enumerate(texts) for j in range(len(t))])
        vectors[rows, cols] = torch.from_numpy(self.static.encode([w for t in texts for w in t]))
        return ids.to(device), vectors.to(device)

class Attention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(context_dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim)

    @override
    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        b, n, d = x.shape
        k, v = self.kv(context).chunk(2, dim=-1)
        q, k, v = (t.view(b, -1, self.heads, d // self.heads).transpose(1, 2) for t in (self.q(x), k, v))
        return self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))

class SpatialTransformer(nn.Module):
    """Self-attention sur les pixels, cross-attention sur les mots, puis MLP."""

    def __init__(self, dim: int, context_dim: int, heads: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dim) for _ in range(3))
        self.self_attn = Attention(dim, dim, heads)
        self.cross_attn = Attention(dim, context_dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    @override
    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        b, c, h, w = x.shape
        s = x.flatten(2).transpose(1, 2)
        n = self.norm1(s)
        s = s + self.self_attn(n, n)
        s = s + self.cross_attn(self.norm2(s), context)
        s = s + self.mlp(self.norm3(s))
        return s.transpose(1, 2).reshape(b, c, h, w)

class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    @override
    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time(F.silu(temb))[:, :, None, None].chunk(2, dim=1)
        h = self.conv2(F.silu(self.norm2(h) * (1 + scale) + shift))
        return self.skip(x) + h

class Stage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, config: ModelConfig, time_dim: int, attend: bool = True):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, time_dim)
        self.attn = SpatialTransformer(out_ch, config.text_dim, config.heads) if attend else None

    @override
    def forward(self, x: Tensor, temb: Tensor, context: Tensor) -> Tensor:
        h = self.res(x, temb)
        return h if self.attn is None else self.attn(h, context)

class TextEncoder(nn.Module):
    """
    Un mot entre comme son vecteur figé projeté, plus une correction apprise par mot du vocabulaire. La correction part à zéro, donc le
    sens vient d'abord du vecteur : un mot inconnu, sans correction, reste lisible par le reste du réseau.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.project = nn.Linear(config.vector_dim, config.text_dim)
        self.tokens = nn.Embedding(config.vocab_size, config.text_dim)
        nn.init.zeros_(self.tokens.weight)
        self.positions = nn.Parameter(torch.zeros(config.text_len, config.text_dim))
        layer = nn.TransformerEncoderLayer(config.text_dim, config.heads, 4 * config.text_dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.text_layers, enable_nested_tensor=False)

    @override
    def forward(self, ids: Tensor, vectors: Tensor) -> Tensor:
        return self.encoder(self.project(vectors) + self.tokens(ids) + self.positions)

class FlowUNet(nn.Module):
    """
    U-Net de flow matching (rectified flow) : x_t = (1 - t) * x0 + t * bruit, le réseau prédit la vitesse (bruit - x0).
    Conditionné par les mots du nom de la texture, via un petit encodeur de texte appris avec lui.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        ch = config.channels
        time_dim = 4 * ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.text = TextEncoder(config)
        self.conv_in = nn.Conv2d(config.image_channels, ch, 3, padding=1)

        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        skip_channels = [ch]
        cur = ch
        for level, mult in enumerate(config.mults):
            for _ in range(config.blocks_per_level):
                self.down.append(Stage(cur, ch * mult, config, time_dim, level >= config.attention_from_level))
                cur = ch * mult
                skip_channels.append(cur)
            if level < len(config.mults) - 1:
                self.downsample.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1))
                skip_channels.append(cur)

        self.mid1 = Stage(cur, cur, config, time_dim)
        self.mid2 = ResBlock(cur, cur, time_dim)

        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for level, mult in reversed(list(enumerate(config.mults))):
            for _ in range(config.blocks_per_level + 1):
                self.up.append(Stage(cur + skip_channels.pop(), ch * mult, config, time_dim, level >= config.attention_from_level))
                cur = ch * mult
            if level > 0:
                self.upsample.append(nn.Conv2d(cur, cur, 3, padding=1))

        self.norm_out = nn.GroupNorm(32, cur)
        self.conv_out = nn.Conv2d(cur, config.image_channels, 3, padding=1)

        # La dernière couche de chaque branche résiduelle part à zéro : chaque bloc commence en identité. Sur 100 textures jamais vues,
        # la loss passe de 0.161 à 0.157 (un seul run, mesuré, donc à la limite du bruit entre deux seeds).
        last_layers: list[nn.Conv2d | nn.Linear] = [self.conv_out]
        for module in self.modules():
            if isinstance(module, ResBlock):
                last_layers.append(module.conv2)
            elif isinstance(module, Attention):
                last_layers.append(module.out)
            elif isinstance(module, SpatialTransformer):
                last_layers.append(cast(nn.Linear, module.mlp[2]))
        for parameter in (p for layer in last_layers for p in layer.parameters()):
            nn.init.zeros_(parameter)

    def time_embedding(self, t: Tensor) -> Tensor:
        half = self.config.channels // 2
        freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
        angles = (t * 1000)[:, None] * freqs
        return self.time_mlp(torch.cat([angles.cos(), angles.sin()], dim=-1))

    @classmethod
    def load(cls, path: Path) -> tuple["FlowUNet", Vocab]:
        """Les poids EMA d'un checkpoint, en évaluation sur le GPU, avec leur vocabulaire."""
        checkpoint = torch.load(path, weights_only=True)
        config = ModelConfig(**checkpoint["config"])
        model = cls(config).cuda().eval()
        model.load_state_dict(checkpoint["ema"])
        return model, Vocab(checkpoint["words"], config.word_vectors)

    @override
    def forward(self, x: Tensor, t: Tensor, ids: Tensor, vectors: Tensor) -> Tensor:
        temb, context = self.time_embedding(t), self.text(ids, vectors)
        per_level = self.config.blocks_per_level

        h = self.conv_in(x)
        skips = [h]
        for i, stage in enumerate(self.down):
            h = stage(h, temb, context)
            skips.append(h)
            if (i + 1) % per_level == 0 and (i + 1) // per_level <= len(self.downsample):
                h = self.downsample[i // per_level](h)
                skips.append(h)

        h = self.mid2(self.mid1(h, temb, context), temb)

        for i, stage in enumerate(self.up):
            h = stage(torch.cat([h, skips.pop()], dim=1), temb, context)
            if (i + 1) % (per_level + 1) == 0 and (i + 1) // (per_level + 1) <= len(self.upsample):
                h = self.upsample[i // (per_level + 1)](F.interpolate(h, scale_factor=2, mode="nearest"))

        return self.conv_out(F.silu(self.norm_out(h)))

class Sampler:
    """
    Intègre l'ODE de t=1 (bruit) à t=0 avec Euler, en classifier-free guidance, pour un batch de taille fixe.

    La guidance ne s'applique qu'entre t=0.2 et t=0.8 (Kynkäänniemi et al. 2024, arXiv 2404.07724), ailleurs une seule passe conditionnée suffit :
    16 steps ainsi coûtent ~40% des 32 steps guidés partout, pour la même fidélité et +35% de diversité sur les noms inventés (mesuré).
    Une guidance de 1 revient donc à ne pas guider, mais une guidance de 0 ne rend plus le tirage inconditionnel hors de l'intervalle.

    Toute la boucle est un seul CUDA graph : le bruit, les mots et la guidance sont des buffers GPU remplis avant chaque replay.
    Les poids sont lus à chaque replay, donc un sampler construit sur l'EMA suit son entraînement sans recapture.
    8 variantes prennent 51 ms contre ~1700 ms en eager pour l'ancienne boucle de 32 steps (mesuré). Pas de torch.compile : il ne gagnait
    qu'un tiers de plus pour 2 min de compilation.
    """

    def __init__(self, model: FlowUNet, batch: int):
        config, device = model.config, next(model.parameters()).device
        self.model = model
        self.noise = torch.zeros(batch, config.image_channels, config.size, config.size, device=device)
        self.ids = torch.zeros(batch, config.text_len, dtype=torch.long, device=device)
        self.vectors = torch.zeros(batch, config.text_len, config.vector_dim, device=device)
        self.guidance = torch.zeros((), device=device)

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(2):
                self.integrate()
        torch.cuda.current_stream().wait_stream(warmup)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self.integrate()

    @torch.no_grad()
    def integrate(self) -> Tensor:
        b, x = self.ids.shape[0], self.noise
        both_ids = torch.cat([self.ids, torch.full_like(self.ids, PAD)])
        both_vectors = torch.cat([self.vectors, torch.zeros_like(self.vectors)])
        for t0, t1 in pairwise(torch.linspace(1, 0, SAMPLING_STEPS + 1).tolist()):
            with torch.autocast(x.device.type, torch.bfloat16):
                if GUIDANCE_INTERVAL[0] <= t0 <= GUIDANCE_INTERVAL[1]:
                    cond, uncond = self.model(torch.cat([x, x]), torch.full((2 * b,), t0, device=x.device), both_ids, both_vectors).float().chunk(2)
                    velocity = uncond + self.guidance * (cond - uncond)
                else:
                    velocity = self.model(x, torch.full((b,), t0, device=x.device), self.ids, self.vectors).float()
            x = x + (t1 - t0) * velocity
        return x.clamp(-1, 1)

    def __call__(self, words: tuple[Tensor, Tensor], guidance: float = 3.0, generator: torch.Generator | None = None) -> Tensor:
        """`words` vient de `Vocab.encode`. Renvoie des images dans [-1, 1], clonées : le replay suivant réécrit la sortie du graph sous un appelant qui la garderait."""
        self.ids.copy_(words[0])
        self.vectors.copy_(words[1])
        self.noise.copy_(torch.randn(self.noise.shape, device=self.noise.device, generator=generator))
        self.guidance.fill_(guidance)
        self.graph.replay()
        return self.out.clone()
