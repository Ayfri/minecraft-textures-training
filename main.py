import hashlib
from pathlib import Path
from typing import override, Literal
import math
import random
import sys

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from pydantic import BaseModel, DirectoryPath
from rich.console import Console
from rich.progress import (
    BarColumn, Progress, SpinnerColumn, TextColumn,
    TimeRemainingColumn, MofNCompleteColumn, track
)
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.prompt import Prompt
import plotille
from transformers import CLIPTextModel, CLIPTokenizer, CLIPTextModelWithProjection
import bitsandbytes as bnb
import numpy as np

# On importe ton script d'extraction
try:
    from extract_textures import extract_mc_textures, version_key
except ImportError:
    print("❌ Erreur: 'extract_textures.py' introuvable. Assure-toi qu'il est dans le même dossier.")
    sys.exit(1)

# --- CONFIGURATION SPEEDRUN (45 min max) ---
class TrainerConfig(BaseModel):
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    data_dir: DirectoryPath
    output_dir: Path = Path("./output_lora")

    # Options de filtrage
    texture_filter: Literal["block", "item", "all"] = "all"

    # RETOUR 512px : Indispensable pour la vitesse.
    # On compense la perte de netteté par le Dataset (Resize Nearest)
    resolution: int = 512

    # LR un peu plus agressif car on fait moins de steps
    lr: float = 1e-4

    # DRASTIQUEMENT MOINS D'EPOCHS
    # 5 epochs suffisent LARGEMENT pour que le modèle apprenne "épée" et "pioche"
    epochs: int = 5

    # BATCH SIZE : On remplit la VRAM
    # Si ça crash (OOM), baisse à 4.
    train_batch_size: int = 8

    # On garde le cache rapide
    cache_batch_size: int = 16

    grad_accumulation: int = 1

    # RANK : 16 est un bon compromis Vitesse/Qualité
    lora_rank: int = 16
    lora_alpha: int = 16

    trigger_prefix: str = "mc_"
    cache_latents: bool = True
    cache_to_disk: bool = True

    debug_mode: bool = False

class MCTextureDataset(torch.utils.data.Dataset):
    def __init__(self, config: TrainerConfig):
        self.config = config
        self.images: list[Path] = []

        if config.texture_filter == "all":
            target_folders = ["block", "item"]
        else:
            target_folders = [config.texture_filter]

        print(f"📂 Scanning folders: {target_folders} in {config.data_dir.name}...")

        for folder in target_folders:
            self.images.extend((config.data_dir / folder).glob("*.png"))

        if not self.images and config.texture_filter == "all":
            self.images = list(config.data_dir.rglob("*.png"))

        # Ordre et sous-échantillon debug déterministes : ils entrent dans la clé du cache de latents.
        self.images = sorted(p for p in self.images if p.is_file())

        if config.debug_mode and len(self.images) > 200:
            random.Random(0).shuffle(self.images)
            self.images = self.images[:200]
            print(f"⚡ DEBUG MODE: Dataset réduit à {len(self.images)} images.")

        print(f"✅ Found {len(self.images)} images for training.")

    def __len__(self) -> int:
        return len(self.images)

    def process_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
        img = img.resize((self.config.resolution, self.config.resolution), Image.Resampling.NEAREST)
        t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
        return (t / 127.5) - 1.0

    @override
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        img_path = self.images[idx]
        pixel_values = self.process_image(img_path)

        trigger = f"{self.config.trigger_prefix}{img_path.stem}"
        type_prompt = "block" if img_path.parent.name == "block" else "item"

        caption = f"{trigger}, pixel art, minecraft {type_prompt}, flat texture"
        return pixel_values, caption

class CachedMCTextureDataset(torch.utils.data.Dataset):
    def __init__(self, latents: torch.Tensor, encoder_hidden_states: torch.Tensor, pooled_prompt_embeds: torch.Tensor):
        self.latents = latents
        self.encoder_hidden_states = encoder_hidden_states
        self.pooled_prompt_embeds = pooled_prompt_embeds

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.latents[idx], self.encoder_hidden_states[idx], self.pooled_prompt_embeds[idx]

class LoRATrainer:
    def __init__(self, config: TrainerConfig):
        self.config = config
        self.console = Console()
        self.accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=config.grad_accumulation)

    def encode_dataset(self, base_dataset: MCTextureDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode toutes les images (VAE) et leurs captions (2 text encoders SDXL), puis libère ces modèles."""
        model_id, device = self.config.model_id, self.accelerator.device
        tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
        text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", dtype=torch.float16, variant="fp16").to(device)
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2", dtype=torch.float16, variant="fp16").to(device)
        vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", dtype=torch.float32).to(device)

        cache_loader = torch.utils.data.DataLoader(
            base_dataset,
            batch_size=self.config.cache_batch_size,
            shuffle=False,
            num_workers=4
        )

        all_latents, all_hidden_states, all_pooled = [], [], []

        with torch.no_grad():
            for batch_pixels, batch_captions in track(cache_loader, description="Encoding..."):
                batch_pixels = batch_pixels.to(device=vae.device, dtype=vae.dtype)
                latents = vae.encode(batch_pixels).latent_dist.sample() * vae.config.scaling_factor
                all_latents.append(latents.cpu().to(dtype=torch.float16))

                inputs_1 = tokenizer(batch_captions, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
                inputs_2 = tokenizer_2(batch_captions, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)

                prompt_embeds_1 = text_encoder(inputs_1.input_ids, output_hidden_states=True).hidden_states[-2]
                prompt_embeds_2_out = text_encoder_2(inputs_2.input_ids, output_hidden_states=True)
                pooled = prompt_embeds_2_out.text_embeds
                prompt_embeds_2 = prompt_embeds_2_out.hidden_states[-2]
                hidden_states = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

                all_hidden_states.append(hidden_states.cpu().to(dtype=torch.float16))
                all_pooled.append(pooled.cpu().to(dtype=torch.float16))

        del vae, text_encoder, text_encoder_2
        torch.cuda.empty_cache()

        return torch.cat(all_latents), torch.cat(all_hidden_states), torch.cat(all_pooled)

    def setup(self):
        base_dataset = MCTextureDataset(self.config)

        if len(base_dataset) == 0:
            self.console.print("[red]❌ Aucune image trouvée avec ce filtre ! Vérifie tes dossiers.[/red]")
            sys.exit(1)

        self.unet = UNet2DConditionModel.from_pretrained(self.config.model_id, subfolder="unet", dtype=torch.float16, variant="fp16")
        self.noise_scheduler = DDPMScheduler.from_pretrained(self.config.model_id, subfolder="scheduler")

        # La clé couvre la liste exacte des images : changer de version Minecraft, de filtre ou ré-extraire ne réutilise pas un vieux cache.
        cache_key = "|".join([self.config.model_id, str(self.config.resolution), self.config.trigger_prefix, *map(str, base_dataset.images)])
        cache_file = Path(f"./.cache/turbo_final_{hashlib.md5(cache_key.encode()).hexdigest()}.pt")

        if self.config.cache_latents and self.config.cache_to_disk and cache_file.exists():
            self.console.print(f"[bold green]📦 Loading Cache ({self.config.texture_filter})...[/bold green]")
            cached_data = torch.load(cache_file, weights_only=True)
            latents, hidden_states, pooled = cached_data["latents"], cached_data["hidden_states"], cached_data["pooled"]
        else:
            self.console.print(f"[bold yellow]⚡ Encoding {self.config.texture_filter} textures...[/bold yellow]")
            latents, hidden_states, pooled = self.encode_dataset(base_dataset)

            if self.config.cache_to_disk:
                cache_file.parent.mkdir(exist_ok=True)
                torch.save({"latents": latents, "hidden_states": hidden_states, "pooled": pooled}, cache_file)

        dataset = CachedMCTextureDataset(latents, hidden_states, pooled)

        self.unet.enable_gradient_checkpointing()
        self.unet.requires_grad_(False)

        lora_conf = LoraConfig(r=self.config.lora_rank, lora_alpha=self.config.lora_alpha, target_modules=["to_k", "to_q", "to_v", "to_out.0"])
        self.unet = get_peft_model(self.unet, lora_conf)
        self.optimizer = bnb.optim.AdamW8bit(self.unet.parameters(), lr=self.config.lr)

        self.train_dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.config.train_batch_size, shuffle=True)
        self.unet, self.optimizer, self.train_dataloader = self.accelerator.prepare(self.unet, self.optimizer, self.train_dataloader)

    def train(self):
        self.setup()
        self.console.print(f"[bold green]🚀 Training ({self.config.texture_filter}) started![/bold green]")

        loss_history = []
        max_history = 60

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            TextColumn("• Loss: [red]{task.fields[loss]:.4f}[/red]"),
            console=self.console,
            expand=True
        )

        layout = Layout()
        layout.split_column(
            Layout(name="graph", size=15),
            Layout(name="progress", size=3)
        )

        total_steps = self.config.epochs * len(self.train_dataloader)
        task = progress.add_task("Cooking textures...", total=total_steps, loss=0.0)

        resolution = self.config.resolution
        # SDXL micro-conditioning : (taille d'origine, crop, taille cible), identique pour toutes les images.
        time_ids = [resolution, resolution, 0, 0, resolution, resolution]

        with Live(layout, console=self.console, refresh_per_second=4) as live:
            for epoch in range(self.config.epochs):
                self.unet.train()
                for step, batch in enumerate(self.train_dataloader):
                    with self.accelerator.accumulate(self.unet):
                        latents, encoder_hidden_states, pooled_prompt_embeds = batch
                        latents = latents.to(self.accelerator.device, dtype=self.unet.dtype)
                        encoder_hidden_states = encoder_hidden_states.to(self.accelerator.device, dtype=self.unet.dtype)
                        pooled_prompt_embeds = pooled_prompt_embeds.to(self.accelerator.device, dtype=self.unet.dtype)

                        noise = torch.randn_like(latents)
                        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                        add_time_ids = torch.tensor([time_ids], device=latents.device, dtype=latents.dtype).repeat(latents.shape[0], 1)
                        added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids}

                        model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states, added_cond_kwargs=added_cond_kwargs).sample
                        loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                        self.accelerator.backward(loss)
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                        current_loss = loss.item()
                        loss_history.append(current_loss)
                        if len(loss_history) > max_history: loss_history.pop(0)

                        progress.update(task, advance=1, loss=current_loss)

                        y_max = math.ceil(max(loss_history) * 100) / 100 if loss_history else 0.1
                        fig = plotille.Figure()
                        fig.width = 120
                        fig.height = 10
                        fig.x_label = "Steps"
                        fig.y_label = "Loss"
                        fig.set_x_limits(min_=0, max_=max_history)
                        fig.set_y_limits(min_=0, max_=y_max)
                        fig.color_mode = 'byte'
                        fig.plot(list(range(len(loss_history))), loss_history, lc=208)

                        layout["graph"].update(Panel(fig.show(), title=f"Loss Evolution (Max: {y_max})", border_style="blue"))
                        layout["progress"].update(progress)

        self.config.output_dir.mkdir(exist_ok=True)
        self.accelerator.unwrap_model(self.unet).save_pretrained(self.config.output_dir)
        self.console.print(f"[bold cyan]✨ Done! Saved to {self.config.output_dir}[/bold cyan]")

def start_training_wizard():
    console = Console()
    base_dir = Path("./textures")

    texture_dirs = sorted((d.name for d in base_dir.iterdir() if d.is_dir()), key=version_key, reverse=True) if base_dir.exists() else []

    if not texture_dirs:
        console.print("[red]❌ Dossier textures vide ou introuvable. Lance d'abord l'extraction (Option 1).[/red]")
        return

    version = Prompt.ask("Sur quelle version ?", choices=texture_dirs, default=texture_dirs[0])

    filter_choice = Prompt.ask("Type de textures ?", choices=["blocks", "items", "tout"], default="tout")
    filter_map = {"blocks": "block", "items": "item", "tout": "all"}

    debug = Prompt.ask("Mode Debug (Max 200 images, ultra rapide) ?", choices=["y", "n"], default="n") == "y"

    conf = TrainerConfig(
        data_dir=base_dir / version,
        debug_mode=debug,
        texture_filter=filter_map[filter_choice]
    )

    trainer = LoRATrainer(conf)
    trainer.train()

if __name__ == "__main__":
    console = Console()
    console.print(Panel.fit(
        "[bold cyan]Minecraft Texture Training Launcher (Ultimate)[/bold cyan]",
        border_style="blue"
    ))

    console.print("[bold blue]1.[/bold blue] Extraire les textures")
    console.print("[bold blue]2.[/bold blue] Lancer l'entraînement LoRA")
    console.print("[bold blue]3.[/bold blue] Les deux (Enchaîner)")
    console.print("[bold blue]q.[/bold blue] Quitter")
    console.print("")

    choice = Prompt.ask(
        "Que veux-tu faire ?",
        choices=["1", "2", "3", "q"],
        default="2"
    )

    if choice == "1":
        extract_mc_textures()
    elif choice == "2":
        start_training_wizard()
    elif choice == "3":
        extract_mc_textures()
        start_training_wizard()
    elif choice == "q":
        console.print("[yellow]Bye![/yellow]")
