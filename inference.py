import re
from pathlib import Path
from uuid import uuid4

import torch
from rich.console import Console
from rich.panel import Panel
from rich.prompt import FloatPrompt, Prompt

from model import FlowUNet, ModelConfig, Sampler, Vocab
from preview import sheet, to_images

# Hors de ./textures, qui ne contient que les dumps de Minecraft utilisés pour l'entraînement.
generate_folder = Path("./generated")
checkpoint_path = Path("./output/model.pt")
VARIANTS = 8
SHEET_SCALE = 16

def generate_texture():
    console = Console()
    console.print(Panel.fit("[bold cyan]Inference (Flow Matching)[/bold cyan]", border_style="blue"))

    if not checkpoint_path.exists():
        console.print(f"[red]❌ Modèle introuvable : {checkpoint_path}[/red]")
        return

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    vocab = Vocab(checkpoint["words"])
    model = FlowUNet(config).cuda().eval()
    model.load_state_dict(checkpoint["ema"])
    sampler = Sampler(model, VARIANTS)

    kinds = [k for k in ("block", "item") if k in vocab.index]
    generate_folder.mkdir(exist_ok=True)

    while True:
        name = Prompt.ask("\nTexture name (ex: 'diamond_sword', 'q' pour quitter)", default="diamond_ore")
        if name.lower() in ["q", "exit"]: break

        kind = Prompt.ask("Type", choices=kinds, default=kinds[0])
        guidance = FloatPrompt.ask("Guidance", default=3.0)

        words = Vocab.split(kind, name)
        unknown = [w for w in words if w not in vocab.index]
        if unknown:
            console.print(f"[yellow]⚠ Mots inconnus, ignorés : {', '.join(unknown)}[/yellow]")

        ids = torch.tensor([vocab.encode(words, config.text_len)] * VARIANTS, device="cuda")
        console.print(f"Generating {VARIANTS} variants of [italic]{' '.join(words)}[/italic]...")
        images = to_images(sampler(ids, guidance))

        base_name = f"gen_{re.sub(r'\W+', '_', name)}_{uuid4().hex[:6]}"
        for i, image in enumerate(images):
            image.save(generate_folder / f"{base_name}_{i}.png")

        sheet(images, SHEET_SCALE).save(generate_folder / f"{base_name}_sheet.png")
        console.print(f"[bold green]✨ Saved:[/bold green] {base_name}_sheet.png (+ {VARIANTS} PNG {config.size}x{config.size})")

if __name__ == "__main__":
    generate_texture()
