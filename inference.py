import re
from pathlib import Path
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel
from rich.prompt import FloatPrompt, Prompt

from model import FlowUNet, Sampler, Vocab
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

    model, vocab = FlowUNet.load(checkpoint_path)
    config = model.config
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
            console.print(f"[yellow]⚠ Mots jamais vus à l'entraînement, compris par leur seul vecteur : {', '.join(unknown)}[/yellow]")

        console.print(f"Generating {VARIANTS} variants of [italic]{' '.join(words)}[/italic]...")
        images = to_images(sampler(vocab.encode([words] * VARIANTS, config.text_len), guidance))

        base_name = f"gen_{re.sub(r'\W+', '_', name)}_{uuid4().hex[:6]}"
        for i, image in enumerate(images):
            image.save(generate_folder / f"{base_name}_{i}.png")

        sheet(images, SHEET_SCALE).save(generate_folder / f"{base_name}_sheet.png")
        console.print(f"[bold green]✨ Saved:[/bold green] {base_name}_sheet.png (+ {VARIANTS} PNG {config.size}x{config.size})")

if __name__ == "__main__":
    generate_texture()
