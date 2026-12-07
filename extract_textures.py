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
from typing import cast

from PIL import Image
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

TEXTURES_ROOT = "assets/minecraft/textures/"
WORKERS = os.cpu_count() or 1
# Textures teintées par le code (BlockColors) sans item qui porte leur couleur. Valeurs lues dans le jar 26.3 : redstone à puissance 15
# (formule de RedstoneWireBlock), tiges (constante -2046180), herbe et feuillage sec des colormaps au point (0.5, 1.0) des items, eau de plains.
REDSTONE, STEM, GRASS, DRY_FOLIAGE, WATER = 0xFF3300, 0xE0C71C, 0x7CBD6B, 0xA37146, 0x3F76E4
BLOCK_TINTS = {
    "block/redstone_dust_dot": REDSTONE, "block/redstone_dust_line0": REDSTONE, "block/redstone_dust_line1": REDSTONE,
    "block/melon_stem": STEM, "block/pumpkin_stem": STEM, "block/attached_melon_stem": STEM, "block/attached_pumpkin_stem": STEM,
    "block/pink_petals_stem": GRASS, "block/wildflowers_stem": GRASS, "block/tall_grass_bottom": GRASS, "block/large_fern_bottom": GRASS,
    "block/leaf_litter": DRY_FOLIAGE, "block/water_still": WATER, "block/water_flow": WATER,
}

# Textures de block/ et item/ qui ne sont pas un bloc ou un item complet : fissures de minage, debug, calques posés sur une autre texture,
# morceaux du bundle ouvert, et les frames d'aiguille de la montre, des boussoles et de la lumière : 144 quasi-doublons (7% du dataset)
# dont seule la _00 est gardée, comme la première frame des textures animées.
INTERNAL = re.compile(r"destroy_(oit_)?stage_\d|debug2?|.+_overlay|.*bundle_open_(back|front)|(clock|compass|recovery_compass|light)_(0[1-9]|[1-9]\d)")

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

class Tints:
    """
    Couleur par défaut des textures en niveaux de gris que le jeu colore au rendu (herbe, feuilles, redstone, cuir...).

    Le jeu multiplie ces textures par une couleur de biome ou d'état : sans elle, "grass" et "redstone" seraient appris gris.
    Quelles textures et quelle couleur viennent des données du jar : les faces `tintindex` des modèles, colorées par les `tints` des
    définitions d'items (items/*.json). Les blocs sans item teinté (redstone posée, eau, tiges...) viennent de `BLOCK_TINTS`.
    """

    def __init__(self, jar: zipfile.ZipFile):
        self.jar = jar
        with Image.open(io.BytesIO(jar.read(f"{TEXTURES_ROOT}colormap/grass.png"))) as img:
            self.grass_map = img.convert("RGB")
        self.models: dict[str, list[dict[str, object]]] = {}

    def grass(self, temperature: float, downfall: float) -> int:
        """ColorMapColorUtil.get du jeu : la colormap est lue en (1 - température, 1 - pluie * température)."""
        r, g, b = cast(tuple[int, int, int], self.grass_map.getpixel((int((1 - temperature) * 255), int((1 - downfall * temperature) * 255))))
        return r << 16 | g << 8 | b

    def chain(self, name: str) -> list[dict[str, object]]:
        """Le modèle puis ses parents, jusqu'au modèle racine (les "builtin/" n'ont pas de fichier)."""
        if name not in self.models:
            model = json.loads(self.jar.read(f"assets/minecraft/models/{name}.json"))
            parent = cast(str, model.get("parent", "")).removeprefix("minecraft:")
            self.models[name] = [model, *(self.chain(parent) if parent and not parent.startswith("builtin/") else [])]
        return self.models[name]

    def tinted(self, name: str) -> dict[int, set[str]]:
        """Textures de chaque tintindex du modèle. Un item "generated" sans éléments teinte son layerN avec le tintindex N."""
        chain = self.chain(name)
        textures: dict[str, str | dict[str, str]] = {}
        for model in reversed(chain):
            textures.update(cast(dict[str, str | dict[str, str]], model.get("textures", {})))

        def resolve(ref: str | dict[str, str]) -> str:
            """Une texture est un chemin, une référence "#nom" ou, dans les modèles récents, un objet {"sprite": chemin, ...}."""
            while True:
                ref = ref["sprite"] if isinstance(ref, dict) else ref
                if not ref.startswith("#"):
                    return ref.removeprefix("minecraft:")
                ref = textures.get(ref[1:], "")

        elements = next((cast(list[dict[str, dict[str, dict[str, object]]]], m["elements"]) for m in chain if "elements" in m), None)
        out: dict[int, set[str]] = {}
        if elements is None:
            for key, ref in textures.items():
                if key.startswith("layer"):
                    out.setdefault(int(key.removeprefix("layer")), set()).add(resolve(ref))
            return out
        for element in elements:
            for face in element.get("faces", {}).values():
                if "tintindex" in face:
                    out.setdefault(cast(int, face["tintindex"]), set()).add(resolve(cast(str | dict[str, str], face["texture"])))
        return out

    def colors(self) -> dict[str, int]:
        """Texture ("block/oak_leaves") -> couleur RGB 0xRRGGBB."""
        out = dict(BLOCK_TINTS)
        for path in (n for n in self.jar.namelist() if n.startswith("assets/minecraft/items/") and n.endswith(".json")):
            for model, tints in item_models(json.loads(self.jar.read(path))):
                for index, textures in self.tinted(model).items():
                    if index >= len(tints):
                        continue
                    tint = tints[index]
                    color = self.grass(cast(float, tint["temperature"]), cast(float, tint["downfall"])) | 0xFF000000 if tint["type"] == "minecraft:grass" else cast(int, tint.get("value", tint.get("default")))
                    # Alpha nul : le calque est invisible tant qu'il n'est pas teint (ex : la teinture par défaut de l'armure de loup).
                    if color >> 24 & 0xFF:
                        for texture in textures:
                            out.setdefault(texture, color & 0xFFFFFF)
        return out

def item_models(node: object) -> list[tuple[str, list[dict[str, object]]]]:
    """Les (modèle, tints) d'une définition d'item, quelle que soit la profondeur (select, condition, composite...)."""
    if isinstance(node, list):
        return [found for child in node for found in item_models(child)]
    if not isinstance(node, dict):
        return []
    node = cast(dict[str, object], node)
    found = [found for child in node.values() for found in item_models(child)]
    if node.get("type") == "minecraft:model" and "tints" in node:
        found.append((cast(str, node["model"]).removeprefix("minecraft:"), cast(list[dict[str, object]], node["tints"])))
    return found

def tint(png: bytes, color: int) -> bytes:
    """Multiplie le RGB par la couleur, comme le jeu au rendu. L'alpha ne change pas."""
    with Image.open(io.BytesIO(png)) as img:
        rgba = img.convert("RGBA")
        *channels, alpha = rgba.split()
        tinted = [c.point(lambda v, f=(color >> shift & 0xFF): v * f // 255) for c, shift in zip(channels, (16, 8, 0))]
        out = io.BytesIO()
        Image.merge("RGBA", (*tinted, alpha)).save(out, "PNG")
        return out.getvalue()

def extract_version(jar_path: Path, output_dir: Path, clean_only: bool) -> tuple[int, int, int]:
    """
    Extrait les textures du jar dans output_dir et renvoie (textures extraites, dont animées, dont teintes).

    Les textures animées sont réduites à leur première frame : garder toutes les frames sur-représenterait
    ces textures dans le dataset et pousserait le modèle à les sur-apprendre. Les .mcmeta ne sont pas écrits.
    Les textures grises que le jeu colore au rendu sont écrites avec leur couleur par défaut (voir `Tints`).
    """
    prefixes = (f"{TEXTURES_ROOT}block/", f"{TEXTURES_ROOT}item/") if clean_only else (TEXTURES_ROOT,)

    with zipfile.ZipFile(jar_path) as jar:
        names = jar.namelist()
        mcmetas = {n for n in names if n.endswith(".mcmeta")}
        # Les jars 26.x contiennent des entrées de dossier ("assets/minecraft/textures/block/") à ignorer.
        textures = [
            n for n in names
            if n.startswith(prefixes) and not n.endswith(("/", ".mcmeta")) and not (clean_only and INTERNAL.fullmatch(Path(n).stem))
        ]
        colors = Tints(jar).colors()

        def extract_one(name: str) -> tuple[bool, bool]:
            data = jar.read(name)
            animation = None
            if f"{name}.mcmeta" in mcmetas:
                animation = json.loads(jar.read(f"{name}.mcmeta")).get("animation")
            if animation is not None:
                data = first_frame(data, animation.get("width"), animation.get("height"))
            color = colors.get(name.removeprefix(TEXTURES_ROOT).removesuffix(".png"))
            if color is not None:
                data = tint(data, color)

            (output_dir / name.removeprefix(TEXTURES_ROOT)).write_bytes(data)
            return animation is not None, color is not None

        # Un mkdir par fichier coûtait ~35% du temps d'extraction (mesuré), alors qu'il n'y a qu'environ 190 dossiers.
        for folder in {(output_dir / n.removeprefix(TEXTURES_ROOT)).parent for n in textures}:
            folder.mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(extract_one, textures))

    return len(textures), sum(a for a, _ in results), sum(t for _, t in results)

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
    total, animated, tinted = extract_version(mc_path / choice / f"{choice}.jar", output_dir, clean_only)

    console.print(
        f"\n[bold green]✔ Terminé ![/bold green] {total} textures dont {animated} animées (première frame seulement) et {tinted} recolorées "
        f"dans : [yellow]{output_dir.absolute()}[/yellow]"
    )

if __name__ == "__main__":
    extract_mc_textures()
