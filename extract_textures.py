# /// script
# dependencies = ["rich", "Pillow"]
# ///

import io
import json
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

TEXTURES_ROOT = "assets/minecraft/textures/"
WORKERS = os.cpu_count() or 1

def version_key(name: str) -> tuple[bool, tuple[int, ...]]:
    """Clé de tri : les releases ("26.3") passent avant les snapshots ("26.3-snapshot-6") et les builds historiques."""
    return re.fullmatch(r"\d+(\.\d+)+", name) is not None, tuple(map(int, re.findall(r"\d+", name)))

def first_frame(png: bytes, width: int | None, height: int | None) -> bytes:
    """Renvoie le PNG de la première frame d'une planche d'animation (width/height viennent du .mcmeta)."""
    with Image.open(io.BytesIO(png)) as img:
        # Sans width/height, les frames sont carrées. Depuis 1.20, un mcmeta peut fixer une frame rectangulaire
        # et les frames peuvent être rangées en grille (ex: gui/sprites/friends/loading).
        side = min(img.size)
        frame_w = width or (img.width if height else side)
        frame_h = height or (frame_w if width else side)

        if (frame_w, frame_h) == img.size:
            return png

        out = io.BytesIO()
        img.crop((0, 0, frame_w, frame_h)).save(out, "PNG")
        return out.getvalue()

def extract_version(jar_path: Path, output_dir: Path, clean_only: bool) -> tuple[int, int]:
    """
    Extrait les textures du jar dans output_dir et renvoie (textures extraites, dont animées).

    Les textures animées sont réduites à leur première frame : garder toutes les frames sur-représenterait
    ces textures dans le dataset et pousserait le LoRA à les sur-apprendre. Les .mcmeta ne sont pas écrits.
    """
    prefixes = (f"{TEXTURES_ROOT}block/", f"{TEXTURES_ROOT}item/") if clean_only else (TEXTURES_ROOT,)

    with zipfile.ZipFile(jar_path) as jar:
        names = jar.namelist()
        mcmetas = {n for n in names if n.endswith(".mcmeta")}
        # Les jars 26.x contiennent des entrées de dossier ("assets/minecraft/textures/block/") à ignorer.
        textures = [n for n in names if n.startswith(prefixes) and not n.endswith(("/", ".mcmeta"))]

        def extract_one(name: str) -> bool:
            data = jar.read(name)
            animation = None
            if f"{name}.mcmeta" in mcmetas:
                animation = json.loads(jar.read(f"{name}.mcmeta")).get("animation")
            if animation is not None:
                data = first_frame(data, animation.get("width"), animation.get("height"))

            (output_dir / name.removeprefix(TEXTURES_ROOT)).write_bytes(data)
            return animation is not None

        # Un mkdir par fichier coûtait ~35% du temps d'extraction (mesuré), alors qu'il n'y a qu'environ 190 dossiers.
        for folder in {(output_dir / n.removeprefix(TEXTURES_ROOT)).parent for n in textures}:
            folder.mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(WORKERS) as pool:
            animated = sum(pool.map(extract_one, textures))

    return len(textures), animated

def extract_mc_textures() -> None:
    console = Console()

    mc_path = Path(os.environ["APPDATA"]) / ".minecraft" / "versions"

    if not mc_path.exists():
        console.print("[red]✖ Dossier .minecraft introuvable. Vérifie ton install.[/red]")
        return

    versions = [d.name for d in mc_path.iterdir() if d.is_dir() and (d / f"{d.name}.jar").exists()]
    # Tri naturel (26.3 > 26.2 > 1.21.11) avec les releases avant les snapshots, sinon le tri alphabétique met "survivaltest" en tête.
    versions.sort(key=version_key, reverse=True)

    if not versions:
        console.print("[yellow]⚠ Aucune version avec un .jar n'a été trouvée.[/yellow]")
        return

    if len(versions) > 15:
        console.print(Panel(
            Columns(versions[:15], equal=True, expand=True),
            title=f"Versions de Minecraft ({len(versions)} trouvées, 15 plus récentes)",
            border_style="cyan"
        ))
        console.print("[italic gray]... (utilise le prompt ci-dessous pour une autre version)[/italic gray]")
    else:
        table = Table(title="Versions de Minecraft installées")
        table.add_column("Nom de la version", style="cyan")
        for v in versions:
            table.add_row(v)
        console.print(table)

    choice = Prompt.ask(
        "Quelle version tu veux dump ?",
        choices=versions,
        default=versions[0],
        show_choices=False # Pour éviter de flood le terminal si erreur
    )
    clean_only = Prompt.ask("Ne garder que 'block' et 'item' ?", choices=["y", "n"], default="y") == "y"

    output_dir = Path("./textures") / choice
    console.print(f"[bold green]Extraction des textures de {choice}...[/bold green]")
    total, animated = extract_version(mc_path / choice / f"{choice}.jar", output_dir, clean_only)

    console.print(f"\n[bold green]✔ Terminé ![/bold green] {total} textures dont {animated} animées (première frame seulement) dans : [yellow]{output_dir.absolute()}[/yellow]")

if __name__ == "__main__":
    extract_mc_textures()
