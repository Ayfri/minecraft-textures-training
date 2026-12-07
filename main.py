import copy
import logging
import math
import random
import sys
import time
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import numpy as np
import plotille
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, DirectoryPath
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.prompt import Prompt
from torch import Tensor

from extract_textures import MOD_TEXTURES, extract_mc_textures, extract_mod_textures, version_key
from model import PAD, FlowUNet, ModelConfig, Sampler, Vocab
from preview import sheet, terminal_view, to_images

# Les textures suivies pendant l'entraînement : "emerald_pickaxe" n'existe pas dans le jeu, c'est le test de composition (mots connus, assemblage nouveau).
PREVIEW_PROMPTS = [
    ("item", "diamond_sword"), ("item", "golden_apple"), ("item", "emerald_pickaxe"),
    ("block", "diamond_ore"), ("block", "oak_planks"), ("block", "grass_block_side"),
]

def timed_logger() -> logging.Logger:
    logger = logging.getLogger("mc-flow")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

class TrainerConfig(BaseModel):
    data_dir: DirectoryPath
    output_dir: Path = Path("./output")

    texture_filter: Literal["block", "item", "all"] = "all"
    # Ajoute les textures des mods au style vanilla extraites dans MOD_TEXTURES (menu, option 4).
    mods: bool = False
    debug_images: int = 200
    debug_mode: bool = False

    # Plafond de durée : le nombre de steps est déduit de la vitesse mesurée, `steps` n'est qu'un maximum.
    max_minutes: float = 5.0
    steps: int = 20_000
    batch_size: int = 128
    lr: float = 5e-4
    warmup_steps: int = 300
    ema_decay: float = 0.999
    # Une condition sur dix est vidée pour apprendre aussi le cas "sans texte", requis par le classifier-free guidance.
    uncond_prob: float = 0.1
    # Chaque mot (hors "block"/"item") est en plus retiré avec cette probabilité : un nom complet n'agit plus comme l'identifiant unique
    # d'une texture à mémoriser, chaque mot doit porter son sens seul. Sur 100 textures jamais vues, la loss passe de 0.367 à 0.217 (mesuré).
    word_dropout: float = 0.15

    # Cette part des textures sert de validation : sur des textures jamais vues, la loss touche son minimum vers 3000 steps puis remonte
    # (0.144, puis 0.210 à 7760, mesuré) alors que celle d'entraînement baisse toujours. Le meilleur EMA en validation est gardé, et le run s'arrête après `patience` steps sans mieux.
    validation: float = 0.05
    patience: int = 1_500

    plain: bool = False
    log_every: int = 50
    # Les aperçus et la validation tournent ensemble.
    preview_every: int = 200

def load_dataset(config: TrainerConfig, console: Console) -> tuple[Tensor, list[list[str]], int]:
    """
    Charge les textures en RGBA à la résolution du modèle, avec le texte (dossier + mots du nom) de chacune.
    Les textures de mods (`config.mods`) viennent après celles du jeu, dont le nombre est aussi renvoyé.
    """
    folders = ["block", "item"] if config.texture_filter == "all" else [config.texture_filter]
    paths = sorted(p for folder in folders for p in (config.data_dir / folder).glob("*.png"))

    if not paths and config.texture_filter == "all":
        paths = sorted(config.data_dir.rglob("*.png"))

    if config.debug_mode and len(paths) > config.debug_images:
        random.Random(0).shuffle(paths)
        paths = paths[:config.debug_images]
        console.print(f"⚡ DEBUG MODE: dataset réduit à {len(paths)} images.")

    vanilla = len(paths)
    if config.mods:
        mod_paths = sorted(p for folder in folders for p in MOD_TEXTURES.glob(f"*/{folder}/*.png"))
        if config.debug_mode:
            random.Random(0).shuffle(mod_paths)
            mod_paths = mod_paths[:config.debug_images]
        paths += mod_paths

    size = ModelConfig.model_fields["size"].default
    images = []
    for path in paths:
        with Image.open(path) as img:
            images.append(np.array(img.convert("RGBA").resize((size, size), Image.Resampling.NEAREST)))

    # Les doublons au pixel près (transparence ignorée) gonflent le poids d'une image et peuvent faire fuir une texture de validation dans
    # l'entraînement : 12 dans le jeu (obsidian = enchanting_table_bottom), 190 dans les mods (17 firefly_bottle de couleurs identiques).
    # Une seule copie reste : celle du jeu avant celle d'un mod, puis le nom le plus court, le plus général. Une texture vide de fichier
    # (clutter:block/empty...) n'apprend rien, seule l'air ajoutée plus bas représente le vide.
    groups: dict[bytes, list[int]] = {}
    for i, image in enumerate(images):
        if image[..., 3].any():
            groups.setdefault(np.where(image[..., 3:] > 0, image, 0).tobytes(), []).append(i)
    keep = sorted(min(group, key=lambda i: (i >= vanilla, len(paths[i].stem))) for group in groups.values())
    vanilla = sum(1 for i in keep if i < vanilla)
    images = [images[i] for i in keep] + [np.zeros((size, size, 4), dtype=np.uint8)]
    # Le jeu n'a pas de fichier pour l'air : une texture vide nommée "air" apprend au modèle ce que veut dire "rien". Placée après les textures
    # du jeu, elle n'est jamais tirée en validation.
    texts = [Vocab.split(paths[i].parent.name, paths[i].stem) for i in keep] + [Vocab.split("block", "air")]

    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    # L'alpha est binaire (un pixel est présent ou non), et la couleur d'un pixel transparent est du bruit dans les PNG : on la neutralise.
    opaque = (pixels[:, 3:] > 0).float()
    pixels = torch.cat([pixels[:, :3] * opaque, opaque * 2 - 1], dim=1)

    return pixels, texts, vanilla

class FlowTrainer:
    """
    Entraîne le U-Net : tout le dataset vit en VRAM et un step entier (batch, forward, backward, Adam, EMA) est un seul CUDA graph.

    Rien dans un step ne revient au CPU : le LR, la décroissance de l'EMA et le compteur de steps sont des tenseurs GPU, la loss
    s'accumule sur le GPU. Lancés kernel par kernel, les milliers de lancements d'un step coûtaient 170 ms pour ~50 ms de calcul (mesuré).
    """

    def __init__(self, config: TrainerConfig):
        self.config = config
        self.console = Console()
        self.device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")

    def setup(self):
        cfg = self.config
        pixels, texts, vanilla = load_dataset(cfg, self.console)
        if not len(pixels):
            self.console.print("[red]❌ Aucune image trouvée avec ce filtre ! Vérifie tes dossiers.[/red]")
            sys.exit(1)

        # La validation ne prend que des textures du jeu : c'est le style du jeu qui décide de l'arrêt, même avec les mods.
        order = torch.randperm(vanilla, generator=torch.Generator().manual_seed(0)).tolist()
        cut = int(vanilla * cfg.validation)
        val, train = torch.tensor(order[:cut]), torch.tensor(order[cut:] + list(range(vanilla, len(texts))))
        # Le vocabulaire ne vient que de l'entraînement : un mot propre à la validation n'a que son vecteur figé, comme un mot inconnu à l'inférence.
        word_vectors = ModelConfig.model_fields["word_vectors"].default
        self.vocab = Vocab.build([texts[i] for i in train.tolist()], word_vectors)
        text_len = max(map(len, texts))
        self.model_config = ModelConfig(vocab_size=len(self.vocab.words), text_len=text_len, word_vectors=word_vectors, vector_dim=self.vocab.static.dim)

        pixels = pixels.to(self.device)
        ids, vectors = self.vocab.encode(texts, text_len, self.device)
        self.images, self.ids = pixels[train], ids[train]
        self.table = self.vocab.table().to(self.device)
        self.preview_words = self.vocab.encode([Vocab.split(*p) for p in PREVIEW_PROMPTS], text_len, self.device)

        # Un seul batch de validation fixe (10 temps x textures de validation, bruit fixe) : deux mesures ne diffèrent que par les poids.
        times = torch.linspace(0.05, 0.95, 10, device=self.device).repeat_interleave(len(val))
        x0 = pixels[val].repeat(10, 1, 1, 1)
        noise = torch.randn(x0.shape, device=self.device, generator=torch.Generator(self.device).manual_seed(0))
        self.val_inputs = (x0 + times[:, None, None, None] * (noise - x0), times, ids[val].repeat(10, 1), vectors[val].repeat(10, 1, 1))
        self.val_target = noise - x0
        self.console.print(f"✅ {len(train)} textures d'entraînement, {len(val)} de validation, {len(self.vocab.words)} mots.")

        self.model = FlowUNet(self.model_config).to(self.device)
        self.ema = copy.deepcopy(self.model).requires_grad_(False).eval()
        # detach() partage le stockage : les listes pour les opérations fusionnées sont construites une seule fois.
        self.model_params = [p.detach() for p in self.model.parameters()]
        self.ema_params = [p.detach() for p in self.ema.parameters()]

        # Un LR en tenseur plus un Adam capturable : le LR change à chaque step sans quitter le graph.
        self.lr = torch.tensor(cfg.lr, device=self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01, fused=True, capturable=True)
        self.step_count = torch.zeros((), device=self.device)
        self.total_steps = torch.tensor(float(cfg.steps), device=self.device)
        self.loss_window = torch.zeros((), device=self.device)

        has_triton = find_spec("triton") is not None
        # Triton génère les kernels fusionnés d'inductor (sur Windows : le paquet triton-windows).
        self.compiled = torch.compile(self.model, dynamic=False) if has_triton else self.model
        params = sum(p.numel() for p in self.model.parameters()) / 1e6
        self.console.print(f"🧠 U-Net {params:.1f}M params, {'torch.compile (triton)' if has_triton else 'eager (triton absent)'} + CUDA graph.")

        with self.console.status("Compilation et capture des graphs (la première fois seulement, ensuite le cache d'inductor sert)..."):
            self.capture()
            self.sampler = Sampler(self.ema, len(PREVIEW_PROMPTS))

    def capture(self):
        """Les trois premiers steps tournent sur un stream annexe (alloue les gradients, compile), le quatrième est capturé."""
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(warmup)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()
        self.loss_window.zero_()

    def step(self):
        cfg = self.config
        device, batch = self.device, cfg.batch_size
        idx = torch.randint(len(self.images), (batch,), device=device)
        x0 = self.images[idx]
        words = torch.rand(batch, self.ids.shape[1], device=device) < cfg.word_dropout
        words[:, 0] = False
        ids = self.ids[idx].masked_fill(words | (torch.rand(batch, 1, device=device) < cfg.uncond_prob), PAD)
        vectors = self.table[ids]

        # Temps en logit-normal : plus de pas au milieu du chemin, là où la vitesse est la plus dure à prédire.
        t = torch.sigmoid(torch.randn(batch, device=device))
        velocity = torch.randn_like(x0) - x0
        xt = x0 + t[:, None, None, None] * velocity

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            pred = self.compiled(xt, t, ids, vectors)
        loss = F.mse_loss(pred.float(), velocity)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Warmup linéaire puis cosinus vers 10% du LR, sur le nombre total de steps (replanifié à chaque fenêtre de log).
        step = self.step_count
        progress = (step / self.total_steps).clamp(max=1)
        self.lr.copy_(cfg.lr * ((step + 1) / cfg.warmup_steps).clamp(max=1) * (0.1 + 0.45 * (1 + torch.cos(math.pi * progress))))

        decay = ((1 + step) / (10 + step)).clamp(max=cfg.ema_decay)
        torch._foreach_mul_(self.ema_params, decay)
        torch._foreach_add_(self.ema_params, torch._foreach_mul(self.model_params, 1 - decay))

        self.step_count += 1
        self.loss_window += loss.detach()

    def preview(self) -> tuple[list[Image.Image], Image.Image]:
        """Les textures suivies, générées par l'EMA avec le même bruit à chaque appel pour que seule la qualité change."""
        generator = torch.Generator(self.device).manual_seed(0)
        images = to_images(self.sampler(self.preview_words, generator=generator))
        return images, sheet(images, 8)

    @torch.no_grad()
    def validate(self) -> float:
        with torch.autocast("cuda", torch.bfloat16):
            return F.mse_loss(self.ema(*self.val_inputs).float(), self.val_target).item()

    def save(self):
        self.config.output_dir.mkdir(exist_ok=True)
        torch.save(
            {"config": self.model_config.model_dump(), "words": self.vocab.words, "ema": self.ema.state_dict()},
            self.config.output_dir / "model.pt",
        )

    def train(self):
        self.setup()
        cfg = self.config
        # Sans terminal interactif (pipe, CI, plain=True) pas de Live : une ligne horodatée tous les log_every steps.
        plain = cfg.plain or not self.console.is_terminal
        logger = timed_logger()
        labels = [name for _, name in PREVIEW_PROMPTS]
        preview_dir = cfg.output_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        evolution: list[Image.Image] = []

        progress = Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), MofNCompleteColumn(),
            TimeElapsedColumn(), TimeRemainingColumn(),
            TextColumn("• {task.fields[speed]:.1f} it/s • Loss: [red]{task.fields[loss]:.4f}[/red] • Val: [green]{task.fields[best]:.4f}[/green] @ {task.fields[best_step]}"),
            console=self.console, expand=True,
        )
        best, best_step = math.inf, 0
        task = progress.add_task("Cooking textures...", total=cfg.steps, loss=0.0, speed=0.0, best=best, best_step=best_step)
        history: list[float] = []
        samples_panel = Panel("", title="Samples", border_style="green")

        def refresh_preview(step: int):
            nonlocal samples_panel
            images, latest = self.preview()
            latest.save(preview_dir / "latest.png")
            evolution.append(latest)
            # Une ligne par aperçu, de haut en bas : la progression de l'entraînement se lit d'un coup d'oeil.
            board = Image.new("RGBA", (latest.width, latest.height * len(evolution)))
            for i, row in enumerate(evolution):
                board.paste(row, (0, i * latest.height))
            board.save(preview_dir / "evolution.png")
            if plain:
                logger.info("preview step %d -> %s", step, preview_dir / "latest.png")
            else:
                samples_panel = Panel(terminal_view(images, labels), title=f"Samples @ step {step}", border_style="green")

        def render(figure: str):
            return Group(Panel(figure, title="Loss Evolution", border_style="blue"), samples_panel, progress)

        logger.info("training started, previews in %s", preview_dir.resolve())
        refresh_preview(0)

        figure = ""
        total = cfg.steps
        budget = cfg.max_minutes * 60
        step = 0
        with nullcontext() if plain else Live(render(""), console=self.console, refresh_per_second=4) as live:
            self.graph.replay()
            torch.cuda.synchronize()
            start = window_start = time.perf_counter()

            while step < total and time.perf_counter() - start < budget:
                self.graph.replay()
                step += 1

                # .item() force une synchronisation GPU : on ne la paie qu'à chaque fenêtre de log.
                if step % cfg.log_every == 0:
                    history = [*history, self.loss_window.item() / cfg.log_every][-120:]
                    self.loss_window.zero_()
                    now = time.perf_counter()
                    speed = cfg.log_every / (now - window_start)
                    window_start = now
                    # Replanifié à chaque fenêtre sur la vitesse moyenne depuis le départ, aperçus et sauvegardes compris : une planification unique
                    # sur les premiers steps arrête le run sur le budget à 91% des steps prévus (7200 sur 7923, mesuré), avant la fin du cosinus.
                    total = min(cfg.steps, max(step, step + int((budget - (now - start)) * step / (now - start))))
                    self.total_steps.fill_(total)
                    progress.update(task, total=total)

                    if live is None:
                        logger.info("step %d/%d | loss %.4f | lr %.2e | %.1f it/s | eta %ds", step, total, history[-1], self.lr.item(), speed, (total - step) / speed)
                    else:
                        progress.update(task, completed=step, loss=history[-1], speed=speed)
                        fig = plotille.Figure()
                        fig.width, fig.height = 120, 8
                        fig.x_label, fig.y_label = f"Steps (x{cfg.log_every})", "Loss"
                        fig.set_x_limits(min_=0, max_=len(history))
                        fig.set_y_limits(min_=0, max_=math.ceil(max(history) * 100) / 100)
                        fig.color_mode = "byte"
                        fig.plot(range(len(history)), history, lc=208)
                        figure = fig.show()

                    if step % cfg.preview_every == 0:
                        refresh_preview(step)
                        if (val := self.validate()) < best:
                            best, best_step = val, step
                            self.save()
                        elif step - best_step >= cfg.patience:
                            total = step
                        progress.update(task, best=best, best_step=best_step)
                        if live is None:
                            logger.info("validation %.4f | best %.4f @ step %d", val, best, best_step)
                    if live is not None:
                        live.update(render(figure))

            refresh_preview(step)
            if live is not None:
                progress.update(task, completed=step, total=step)
                live.update(render(figure))

        if (val := self.validate()) < best:
            best, best_step = val, step
            self.save()
        logger.info("done: %d steps in %.0fs, best validation %.4f @ step %d saved to %s", step, time.perf_counter() - start, best, best_step, cfg.output_dir / "model.pt")

def start_training_wizard():
    console = Console()
    base_dir = Path("./textures")

    texture_dirs = sorted((d.name for d in base_dir.iterdir() if d.is_dir()), key=version_key, reverse=True) if base_dir.exists() else []

    if not texture_dirs:
        console.print("[red]❌ Dossier textures vide ou introuvable. Lance d'abord l'extraction (Option 1).[/red]")
        return

    version = Prompt.ask("Sur quelle version ?", choices=texture_dirs, default=texture_dirs[0])

    filter_choice = Prompt.ask("Type de textures ?", choices=["blocks", "items", "tout"], default="tout")
    filter_map: dict[str, Literal["block", "item", "all"]] = {"blocks": "block", "items": "item", "tout": "all"}

    debug = Prompt.ask("Mode Debug (Max 200 images, ultra rapide) ?", choices=["y", "n"], default="n") == "y"
    mods = any(MOD_TEXTURES.glob("*/*/*.png")) and Prompt.ask("Ajouter les textures de mods ?", choices=["y", "n"], default="n") == "y"

    FlowTrainer(TrainerConfig(
        data_dir=base_dir / version,
        debug_mode=debug,
        texture_filter=filter_map[filter_choice],
        mods=mods,
        # Avec les mods, la validation baisse encore à 5 min (0.133) : l'arrêt anticipé tombe vers 11 min (16400 steps, 0.114, mesuré).
        max_minutes=15 if mods else TrainerConfig.model_fields["max_minutes"].default,
    )).train()

if __name__ == "__main__":
    console = Console()
    console.print(Panel.fit(
        "[bold cyan]Minecraft Texture Training Launcher (Flow Matching)[/bold cyan]",
        border_style="blue"
    ))

    console.print("[bold blue]1.[/bold blue] Extraire les textures")
    console.print("[bold blue]2.[/bold blue] Lancer l'entraînement du U-Net")
    console.print("[bold blue]3.[/bold blue] Les deux (Enchaîner)")
    console.print("[bold blue]4.[/bold blue] Télécharger et extraire les textures de mods au style vanilla (optionnel)")
    console.print("[bold blue]q.[/bold blue] Quitter")
    console.print("")

    choice = Prompt.ask(
        "Que veux-tu faire ?",
        choices=["1", "2", "3", "4", "q"],
        default="2"
    )

    if choice == "1":
        extract_mc_textures()
    elif choice == "2":
        start_training_wizard()
    elif choice == "3":
        extract_mc_textures()
        start_training_wizard()
    elif choice == "4":
        extract_mod_textures()
    elif choice == "q":
        console.print("[yellow]Bye![/yellow]")
