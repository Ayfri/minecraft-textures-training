# /// script
# dependencies = ["rich", "Pillow", "numpy"]
# ///

import io
import json
import math
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

TEXTURES_ROOT = "assets/minecraft/textures/"
GAME_VERSIONS = Path(os.environ.get("APPDATA", "")) / ".minecraft" / "versions"
WORKERS = os.cpu_count() or 1
MODS_DIR = Path("./mods")
MOD_TEXTURES = MODS_DIR / "textures"
# Un namespace ou un nom qui commence par un point est refusé : "assets/../textures/..." écrirait hors du dossier de sortie.
MOD_TEXTURE = re.compile(r"assets/([a-z0-9_-][a-z0-9_.-]*)/textures/(block|item)/([a-z0-9_-][a-z0-9_.-]*)\.png")
# Familles de textures que le jeu teinte au rendu : un mod les livre grises comme le jeu, sans couleur lisible dans ses données.
TINTED_WORDS = {"leaves", "grass", "fern", "vine", "vines", "lily", "stem", "water", "foliage"}
NUMBERED_FAMILY = 10
# Modrinth demande un User-Agent propre à l'application, les agents génériques de bibliothèques HTTP risquent d'être bloqués.
MODRINTH_HEADERS = {"User-Agent": "mc-texture-flow"}
# Mods au style proche du jeu (palette, pixel art 16x16, noms en *_planks, *_bricks, *_ore...) : plus de textures et de mots connus
# pour l'entraînement, sans éloigner le style du vanilla. Leurs textures ne servent qu'à un entraînement local.
VANILLA_LIKE_MODS = [
    "create", "create-deco", "farmers-delight", "quark", "blockus", "spelunkery", "charm", "deeperdarker", "immersive-weathering",
    "clutter", "environmental", "atmospheric", "neapolitan", "upgrade-aquatic", "autumnity", "buzzier-bees", "biomes-o-plenty",
    "regions-unexplored", "ecologics", "natures-spirit", "wilder-wild", "twigs", "galosphere", "mythicmetals", "supplementaries",
    "friends-and-foes",
]
# Textures teintées par le code (BlockColors) sans item qui porte leur couleur. Valeurs lues dans le jar 26.3 : redstone à puissance 15
# (formule de RedstoneWireBlock), tiges (constante -2046180), herbe et feuillage sec des colormaps au point (0.5, 1.0) des items, eau de plains.
REDSTONE, STEM, GRASS, DRY_FOLIAGE, WATER = 0xFF3300, 0xE0C71C, 0x7CBD6B, 0xA37146, 0x3F76E4
BLOCK_TINTS = {
    "block/redstone_dust_dot": REDSTONE, "block/redstone_dust_line0": REDSTONE, "block/redstone_dust_line1": REDSTONE,
    "block/melon_stem": STEM, "block/pumpkin_stem": STEM, "block/attached_melon_stem": STEM, "block/attached_pumpkin_stem": STEM,
    "block/pink_petals_stem": GRASS, "block/wildflowers_stem": GRASS, "block/tall_grass_bottom": GRASS, "block/large_fern_bottom": GRASS,
    "block/leaf_litter": DRY_FOLIAGE, "block/water_still": WATER, "block/water_flow": WATER,
}

# Couleur de chaque effet (MobEffects du jar 26.3, lue au désassembleur) : le jeu teint le liquide d'une potion avec la moyenne des couleurs
# de ses effets. Il n'existe aucune texture "speed_potion" : elles sont générées pour que le modèle apprenne qu'un effet colore le liquide.
EFFECT_COLORS = {
    "speed": 0x33EBFF, "slowness": 0x8BAFE0, "haste": 0xD9C043, "mining_fatigue": 0x4A4217, "strength": 0xFFC700, "instant_health": 0xF82423,
    "instant_damage": 0xA9656A, "jump_boost": 0xFDFF84, "nausea": 0x551D4A, "regeneration": 0xCD5CAB, "resistance": 0x9146F0,
    "fire_resistance": 0xFF9900, "water_breathing": 0x98DAC0, "invisibility": 0xF6F6F6, "blindness": 0x1F1F23, "night_vision": 0xC2FF66,
    "hunger": 0x587653, "weakness": 0x484D48, "poison": 0x87A363, "wither": 0x736156, "health_boost": 0xF87D23, "absorption": 0x2552A5,
    "saturation": 0xF82423, "glowing": 0x94A061, "levitation": 0xCEFFFF, "luck": 0x59C106, "unluck": 0xC0A44D, "slow_falling": 0xF3CFB9,
    "conduit_power": 0x1DC2D1, "dolphins_grace": 0x88A3BE, "bad_omen": 0x0B6138, "hero_of_the_village": 0x44FF44, "darkness": 0x292721,
    "trial_omen": 0x16A6A6, "raid_omen": 0xDE4058, "wind_charged": 0xBDC9FF, "weaving": 0x78695A, "oozing": 0x99FFA3, "infested": 0x8C9B8C,
    "breath_of_the_nautilus": 0x00FFEE,
}
# Potions qu'on peut brasser (Potions du jar 26.3), nommées par leur effet comme on les cherche ("speed" plutôt que "swiftness") : elles
# existent aussi en splash, persistante et flèche trempée. Les autres effets n'ont qu'une potion, pour en apprendre la couleur sans noyer
# le dataset sous les flacons (100 textures en tout).
BREWABLE = {
    "night_vision": ("night_vision",), "invisibility": ("invisibility",), "jump_boost": ("jump_boost",), "fire_resistance": ("fire_resistance",),
    "speed": ("speed",), "slowness": ("slowness",), "turtle_master": ("slowness", "resistance"), "water_breathing": ("water_breathing",),
    "instant_health": ("instant_health",), "instant_damage": ("instant_damage",), "poison": ("poison",), "regeneration": ("regeneration",),
    "strength": ("strength",), "weakness": ("weakness",), "luck": ("luck",), "slow_falling": ("slow_falling",), "wind_charged": ("wind_charged",),
    "weaving": ("weaving",), "oozing": ("oozing",), "infested": ("infested",),
}

def mixed(colors: list[int]) -> int:
    """Moyenne par canal, comme PotionContents pour une potion à plusieurs effets."""
    return sum((sum(c >> shift & 0xFF for c in colors) // len(colors)) << shift for shift in (16, 8, 0))

def potion_variants() -> list[tuple[str, str, int]]:
    """(item de base, nom de la variante, couleur du liquide) de chaque potion et flèche trempée générées."""
    brewable = [(name, mixed([EFFECT_COLORS[e] for e in effects])) for name, effects in BREWABLE.items()]
    others = [(name, color) for name, color in EFFECT_COLORS.items() if name not in BREWABLE]
    return [
        *((kind, f"{name}_{kind}", color) for kind in ("potion", "splash_potion", "lingering_potion", "tipped_arrow") for name, color in brewable),
        *(("potion", f"{name}_potion", color) for name, color in others),
    ]

# Textures de block/ et item/ qui ne sont pas un bloc ou un item complet : fissures de minage, debug, calques posés sur une autre texture
# (overlay, partie lumineuse _emissive/_e/_glow/_shine), particules, morceaux du bundle ouvert, icônes d'emplacement vide et textures "manquantes"
# de mods (damier magenta null_*), et les frames d'aiguille de la montre, des boussoles et de la lumière : 144 quasi-doublons (7% du dataset)
# dont seule la _00 est gardée, comme la première frame des textures animées.
INTERNAL = re.compile(
    r"destroy_(oit_)?stage_\d|debug2?|.+_(overlay|emissive|e|glow|shine|particle)(_?\d+)?|.*bundle_open_(back|front)|empty(_.+)?|(liquid_)?null(_.+)?"
    r"|(clock|compass|recovery_compass|light)_(0[1-9]|[1-9]\d)"
)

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

type Rect = tuple[float, float, float, float]
FULL: Rect = (0.0, 0.0, 16.0, 16.0)
MODEL_FILE = re.compile(r"assets/([a-z0-9_.-]+)/models/(.+)\.json")
# Une texture dont aucun usage ne couvre au moins cette part de ses pixels visibles est une planche d'UV, pas un dessin entier (voir `is_uv_sheet`).
SHEET_COVERAGE = 0.6

def qualified(ref: str) -> str:
    """Identifiant avec namespace : "block/stone" et "minecraft:block/stone" désignent la même ressource."""
    return ref if ":" in ref else f"minecraft:{ref}"

def texture_entry(texture: str) -> str:
    namespace, path = qualified(texture).split(":", 1)
    return f"assets/{namespace}/textures/{path}.png"

def default_uv(direction: str, start: list[float], end: list[float]) -> Rect:
    """UV d'une face sans "uv" explicite, déduite des bornes de l'élément comme le fait le jeu (BlockElement)."""
    (x1, y1, z1), (x2, y2, z2) = start, end
    match direction:
        case "down": return x1, 16 - z2, x2, 16 - z1
        case "up": return x1, z1, x2, z2
        case "north": return 16 - x2, 16 - y2, 16 - x1, 16 - y1
        case "south": return x1, 16 - y2, x2, 16 - y1
        case "west": return z1, 16 - y2, z2, 16 - y1
        case _: return 16 - z2, 16 - y2, 16 - z1, 16 - y1

@dataclass(frozen=True)
class Use:
    """
    Une texture posée par un modèle : sur une face (sa zone d'UV) ou comme calque d'un item "generated" (toute la texture). `natural` dit
    si la zone correspond à la position de la face dans le bloc : les faces naturelles d'éléments voisins recomposent le dessin d'origine.
    `tint` est le tintindex d'une face, ou le numéro d'un calque (`layer`), que le jeu teinte avec la couleur de même indice de l'item.
    """
    texture: str
    tint: int | None
    rect: Rect
    natural: bool
    layer: bool

class Models:
    """
    Les modèles de blocs et d'items de plusieurs jars, par identifiant ("create:block/brass_casing"). Le premier jar qui fournit un modèle gagne :
    avec le mod en premier et le jeu ensuite, les parents d'un mod ("minecraft:block/cube_all") sont trouvés dans le jar du jeu.
    """

    def __init__(self, jars: list[zipfile.ZipFile]):
        self.entries: dict[str, tuple[zipfile.ZipFile, str]] = {}
        for jar in jars:
            for name in jar.namelist():
                if match := MODEL_FILE.fullmatch(name):
                    self.entries.setdefault(f"{match[1]}:{match[2]}", (jar, name))
        self.chains: dict[str, list[dict[str, object]]] = {}

    def chain(self, ref: str) -> list[dict[str, object]]:
        """Le modèle puis ses parents. Un parent sans fichier ("builtin/generated", un mod absent) termine la chaîne, comme un JSON invalide de mod."""
        ref = qualified(ref)
        if ref not in self.chains:
            self.chains[ref] = []
            if entry := self.entries.get(ref):
                try:
                    model = cast(dict[str, object], json.loads(entry[0].read(entry[1])))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return []
                parent = model.get("parent")
                self.chains[ref] = [model, *(self.chain(parent) if isinstance(parent, str) else [])]
        return self.chains[ref]

    def layers(self, ref: str) -> list[str]:
        """Calques d'un item "generated" dans l'ordre (layer0 dessous), vide pour un modèle à éléments."""
        return [use.texture for use in sorted(self.uses(ref), key=lambda use: use.tint or 0)] if not self.has_elements(ref) else []

    def has_elements(self, ref: str) -> bool:
        return any("elements" in model for model in self.chain(ref))

    def uses(self, ref: str) -> list[Use]:
        chain = self.chain(ref)
        textures: dict[str, object] = {}
        for model in reversed(chain):
            textures.update(cast(dict[str, object], model.get("textures", {})))

        def resolve(value: object) -> str | None:
            """Une texture est un chemin, une référence "#nom" ou, dans les modèles récents, un objet {"sprite": chemin, ...}."""
            for _ in range(16):
                value = value.get("sprite") if isinstance(value, dict) else value
                if not isinstance(value, str) or not value:
                    return None
                if not value.startswith("#"):
                    return qualified(value)
                value = textures.get(value[1:])
            return None

        elements = next((cast(list[dict[str, object]], m["elements"]) for m in chain if "elements" in m), None)
        if elements is None:
            layers = ((int(key.removeprefix("layer")), resolve(value)) for key, value in textures.items() if re.fullmatch(r"layer\d+", key))
            return [Use(texture, index, FULL, True, True) for index, texture in layers if texture]
        out: list[Use] = []
        for element in elements:
            start, end = cast(list[float], element.get("from", [0, 0, 0])), cast(list[float], element.get("to", [16, 16, 16]))
            for direction, face in cast(dict[str, dict[str, object]], element.get("faces", {})).items():
                if texture := resolve(face.get("texture")):
                    natural = normalized(default_uv(direction, start, end))
                    rect = normalized(cast(Rect, tuple(cast(list[float], face["uv"])))) if face.get("uv") else natural
                    out.append(Use(texture, cast(int | None, face.get("tintindex")), rect, rect == natural, False))
        return out

    def uses_by_texture(self, namespaces: set[str]) -> dict[str, list[Use]]:
        """Entrée de jar de chaque texture -> tous ses usages par les modèles de ces namespaces."""
        out: dict[str, list[Use]] = {}
        for ref in (r for r in self.entries if r.split(":", 1)[0] in namespaces):
            for use in self.uses(ref):
                out.setdefault(texture_entry(use.texture), []).append(use)
        return out

def normalized(rect: Rect) -> Rect:
    """Zone d'UV rangée (une UV inversée retourne la texture sans changer la zone lue) et ramenée dans la texture."""
    u1, v1, u2, v2 = (min(max(c, 0.0), 16.0) for c in rect)
    return min(u1, u2), min(v1, v2), max(u1, u2), max(v1, v2)

def visible_pixels(png: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png)) as img:
        return np.asarray(img.convert("RGBA"))[..., 3] > 0

def coverage(visible: np.ndarray, uses: list[Use]) -> float | None:
    """
    Part des pixels visibles que les usages de la texture montrent d'un seul tenant, None sans usage connu ou sans pixel visible.
    Les zones naturelles s'additionnent (elles recomposent le dessin), une zone réaffectée par une UV explicite compte seule.
    """
    total = int(visible.sum())
    if not uses or not total:
        return None
    scale = visible.shape[1] / 16
    natural = np.zeros_like(visible)
    best = 0
    for use in uses:
        u1, v1, u2, v2 = use.rect
        window = np.zeros_like(visible)
        window[int(v1 * scale):math.ceil(v2 * scale), int(u1 * scale):math.ceil(u2 * scale)] = True
        if use.natural:
            natural |= window
        else:
            best = max(best, int((visible & window).sum()))
    return max(best, int((visible & natural).sum())) / total

def pieces(visible: np.ndarray) -> int:
    """
    Nombre de morceaux séparés par de la transparence, ceux de moins de 3 pixels ignorés comme du bruit. Les voisins sont 4-connexes :
    en 8-connexité, les pièces d'une planche qui se touchent par un coin (maillons de chaîne, œufs de tortue) ne feraient qu'un morceau.
    """
    seen = np.zeros_like(visible)
    height, width = visible.shape
    count = 0
    for y0, x0 in zip(*np.nonzero(visible), strict=True):
        if seen[y0, x0]:
            continue
        stack, size = [(int(y0), int(x0))], 0
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            size += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and visible[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        count += size >= 3
    return count

def is_uv_sheet(png: bytes, uses: list[Use]) -> bool:
    """
    Planche d'UV (lanterne, chaîne, panneau, pièces de machines de mods) : le modèle en réaffecte des morceaux face par face, et aucun usage
    ne montre l'essentiel du dessin. Un dessin entier découpé entre plusieurs éléments (dessus de chaudron, bibliothèque) se recompose par
    ses zones naturelles et reste. Sans UV réaffectée, il faut en plus plusieurs morceaux séparés ou une texture presque vide (bougie de
    2x6 pixels) : la lave et l'eau, vues seulement au centre d'un chaudron, restent.
    """
    visible = visible_pixels(png)
    share = coverage(visible, uses)
    if share is None or share >= SHEET_COVERAGE:
        return False
    return any(not use.natural for use in uses) or pieces(visible) >= 2 or bool(visible.mean() < 0.1)

class Tints:
    """
    Couleur par défaut des textures en niveaux de gris que le jeu colore au rendu (herbe, feuilles, redstone, cuir...).

    Le jeu multiplie ces textures par une couleur de biome ou d'état : sans elle, "grass" et "redstone" seraient appris gris.
    Quelles textures et quelle couleur viennent des données du jar : les faces `tintindex` des modèles, colorées par les `tints` des
    définitions d'items (items/*.json). Les blocs sans item teinté (redstone posée, eau, tiges...) viennent de `BLOCK_TINTS`.
    """

    def __init__(self, jar: zipfile.ZipFile):
        self.jar = jar
        self.models = Models([jar])
        with Image.open(io.BytesIO(jar.read(f"{TEXTURES_ROOT}colormap/grass.png"))) as img:
            self.grass_map = img.convert("RGB")

    def grass(self, temperature: float, downfall: float) -> int:
        """ColorMapColorUtil.get du jeu : la colormap est lue en (1 - température, 1 - pluie * température)."""
        r, g, b = cast(tuple[int, int, int], self.grass_map.getpixel((int((1 - temperature) * 255), int((1 - downfall * temperature) * 255))))
        return r << 16 | g << 8 | b

    def color(self, tint: dict[str, object]) -> int | None:
        """Couleur ARGB d'une source de teinte, None si son alpha est nul : le calque reste invisible tant qu'il n'est pas teint (armure de loup)."""
        if tint["type"] == "minecraft:grass":
            argb = self.grass(cast(float, tint["temperature"]), cast(float, tint["downfall"])) | 0xFF000000
        else:
            argb = cast(int, tint.get("value", tint.get("default")))
        return argb & 0xFFFFFF if argb >> 24 & 0xFF else None

    def definitions(self) -> list[tuple[str, str, list[dict[str, object]]]]:
        """(item, modèle, tints) de chaque définition d'item du jeu, tous modèles confondus (select, condition, composite...)."""
        return [
            (Path(path).stem, model, tints)
            for path in self.jar.namelist() if path.startswith("assets/minecraft/items/") and path.endswith(".json")
            for model, tints in item_models(json.loads(self.jar.read(path)))
        ]

    def colors(self) -> dict[str, int]:
        """Entrée de jar de la texture -> couleur RGB 0xRRGGBB."""
        out = {texture_entry(texture): color for texture, color in BLOCK_TINTS.items()}
        for _, model, tints in self.definitions():
            for use in self.models.uses(model):
                if use.tint is not None and use.tint < len(tints) and (color := self.color(tints[use.tint])) is not None:
                    out.setdefault(texture_entry(use.texture), color)
        return out

    def layered(self) -> dict[str, list[tuple[str, int | None]]]:
        """
        Items que le jeu dessine en plusieurs calques superposés : entrée de la texture de l'item -> ses calques (entrée, couleur) de bas en haut.
        Seul, chaque fichier est faux : "potion" n'est que le flacon vide (le liquide teint est dans potion_overlay), l'armure de cuir perd
        ses boutons, la flèche trempée est coupée en pointe et en tige. Le modèle de base est celui qui porte le nom de l'item.
        """
        out: dict[str, list[tuple[str, int | None]]] = {}
        for item, model, tints in self.definitions():
            layers = self.models.layers(model)
            if qualified(model) != f"minecraft:item/{item}" or len(layers) < 2:
                continue
            stack: list[tuple[str, int | None]] = []
            for i, layer in enumerate(layers):
                color = self.color(tints[i]) if i < len(tints) else None
                if i >= len(tints) or color is not None:
                    stack.append((texture_entry(layer), color))
            out[texture_entry(f"item/{item}")] = stack
        return out

def item_models(node: object) -> list[tuple[str, list[dict[str, object]]]]:
    """Les (modèle, tints) d'une définition d'item, quelle que soit la profondeur (select, condition, composite...)."""
    if isinstance(node, list):
        return [found for child in node for found in item_models(child)]
    if not isinstance(node, dict):
        return []
    node = cast(dict[str, object], node)
    found = [found for child in node.values() for found in item_models(child)]
    if node.get("type") == "minecraft:model" and isinstance(model := node.get("model"), str):
        found.append((model, cast(list[dict[str, object]], node.get("tints", []))))
    return found

def composite(jar: zipfile.ZipFile, layers: list[tuple[str, int | None]]) -> bytes:
    """Superpose les calques d'un item comme le jeu : chacun teint de sa couleur, la première frame d'un calque animé seulement."""
    canvas: Image.Image | None = None
    for entry, color in layers:
        png = first_frame(jar.read(entry), None, None)
        if color is not None:
            png = tint(png, color)
        with Image.open(io.BytesIO(png)) as img:
            layer = img.convert("RGBA")
        canvas = layer if canvas is None else Image.alpha_composite(canvas, layer)
    out = io.BytesIO()
    cast(Image.Image, canvas).save(out, "PNG")
    return out.getvalue()

def tint(png: bytes, color: int) -> bytes:
    """Multiplie le RGB par la couleur, comme le jeu au rendu. L'alpha ne change pas."""
    with Image.open(io.BytesIO(png)) as img:
        rgba = img.convert("RGBA")
        *channels, alpha = rgba.split()
        tinted = [c.point(lambda v, f=(color >> shift & 0xFF): v * f // 255) for c, shift in zip(channels, (16, 8, 0))]
        out = io.BytesIO()
        Image.merge("RGBA", (*tinted, alpha)).save(out, "PNG")
        return out.getvalue()

def is_gray(png: bytes) -> bool:
    with Image.open(io.BytesIO(png)) as img:
        rgba = np.asarray(img.convert("RGBA")).astype(np.int16)
    rgb = rgba[..., :3][rgba[..., 3] > 0]
    return len(rgb) > 0 and float((rgb.max(axis=1) - rgb.min(axis=1)).mean()) < 4

def extract_jar(
    jar: zipfile.ZipFile, targets: dict[str, Path], colors: dict[str, int], uses: dict[str, list[Use]], mod: bool, tinted: frozenset[str] = frozenset(),
) -> tuple[int, int, int]:
    """
    Écrit chaque texture du jar (clé de `targets`) vers son chemin et renvoie (textures écrites, dont animées, dont teintes).

    Les textures animées sont réduites à leur première frame : garder toutes les frames sur-représenterait
    ces textures dans le dataset et pousserait le modèle à les sur-apprendre. Les .mcmeta ne sont pas écrits.
    `colors` multiplie une texture par sa couleur (voir `Tints`). Les planches d'UV sont écartées d'après leurs `uses` (`is_uv_sheet`).
    Pour un mod (`mod`), seules les frames 16x16 sont gardées (pas de textures HD), et une entrée de `tinted` grise est écartée : le mod
    la teint au rendu avec une couleur de son code, illisible, et elle serait apprise grise.
    """
    mcmetas = {n for n in jar.namelist() if n.endswith(".mcmeta")}

    def extract_one(name: str) -> tuple[bool, bool, bool]:
        data = jar.read(name)
        animation = None
        if mod:
            # Les .mcmeta de mods contredisent parfois leur image : une texture animée n'est gardée que si c'est une bande verticale
            # de frames 16x16, réduite à la première. Une grande image sans .mcmeta est une planche, pas une texture.
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
            if width != 16 or height % 16 or (height > 16 and f"{name}.mcmeta" not in mcmetas):
                return False, False, False
            if height > 16:
                animation = {"width": 16, "height": 16}
            if name in tinted and is_gray(data):
                return False, False, False
        elif f"{name}.mcmeta" in mcmetas:
            animation = json.loads(jar.read(f"{name}.mcmeta")).get("animation")
        if animation is not None:
            data = first_frame(data, animation.get("width"), animation.get("height"))
        if is_uv_sheet(data, uses.get(name, [])):
            return False, False, False
        color = colors.get(name)
        if color is not None:
            data = tint(data, color)
        targets[name].write_bytes(data)
        return True, animation is not None, color is not None

    # Un mkdir par fichier coûtait ~35% du temps d'extraction (mesuré), alors qu'il n'y a qu'environ 190 dossiers.
    for folder in {path.parent for path in targets.values()}:
        folder.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(extract_one, targets))
    return sum(w for w, _, _ in results), sum(a for _, a, _ in results), sum(t for _, _, t in results)

def extract_version(jar_path: Path, output_dir: Path, clean_only: bool) -> tuple[int, int, int]:
    """Extrait les textures du jeu dans output_dir (voir `extract_jar`). Les textures grises que le jeu colore au rendu sont recolorées."""
    prefixes = (f"{TEXTURES_ROOT}block/", f"{TEXTURES_ROOT}item/") if clean_only else (TEXTURES_ROOT,)
    with zipfile.ZipFile(jar_path) as jar:
        # Les jars 26.x contiennent des entrées de dossier ("assets/minecraft/textures/block/") à ignorer.
        targets = {
            n: output_dir / n.removeprefix(TEXTURES_ROOT) for n in jar.namelist()
            if n.startswith(prefixes) and not n.endswith(("/", ".mcmeta")) and not (clean_only and INTERNAL.fullmatch(Path(n).stem))
        }
        tints = Tints(jar)
        if not clean_only:
            return extract_jar(jar, targets, tints.colors(), {}, mod=False)
        # Un item en plusieurs calques est écrit composé sous son nom, ses calques séparés (liquide de potion, pointe de flèche) disparaissent.
        layered = tints.layered()
        for entry in {part for layers in layered.values() for part, _ in layers} | layered.keys():
            targets.pop(entry, None)
        written, animated, tinted = extract_jar(jar, targets, tints.colors(), Models([jar]).uses_by_texture({"minecraft"}), mod=False)
        for entry, layers in layered.items():
            (output_dir / entry.removeprefix(TEXTURES_ROOT)).write_bytes(composite(jar, layers))
        variants = potion_variants()
        for base, name, color in variants:
            (liquid, _), *rest = layered[texture_entry(f"item/{base}")]
            (output_dir / "item" / f"{name}.png").write_bytes(composite(jar, [(liquid, color), *rest]))
        return written + len(layered) + len(variants), animated, tinted + len(layered) + len(variants)

def download_mods(slugs: list[str], folder: Path) -> list[Path]:
    """
    Dernière version publiée de chaque mod sur Modrinth, quels que soient le loader et la version du jeu : seules les textures servent.
    Un jar déjà présent n'est pas retéléchargé.
    """
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(slug: str) -> Path:
        try:
            request = Request(f"https://api.modrinth.com/v2/project/{slug}/version?include_changelog=false", headers=MODRINTH_HEADERS)
            with urlopen(request, timeout=60) as response:
                files = cast(list[dict[str, object]], json.load(response)[0]["files"])
            file = next((f for f in files if f["primary"]), files[0])
            path = folder / cast(str, file["filename"])
            if not path.exists():
                # Écrit à côté puis renommé : un téléchargement coupé ne laisse pas un jar tronqué que le cache prendrait pour complet.
                partial = path.with_suffix(".part")
                with urlopen(Request(cast(str, file["url"]), headers=MODRINTH_HEADERS), timeout=60) as response:
                    partial.write_bytes(response.read())
                partial.replace(path)
            return path
        except Exception as error:
            raise RuntimeError(f"téléchargement du mod {slug!r} impossible") from error

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fetch, slugs))

def extract_mods(jars: list[Path], game_jar: Path, output_dir: Path) -> int:
    """
    Extrait les textures block/item 16x16 de chaque mod dans output_dir/<namespace>/{block,item} et renvoie leur nombre.
    Le namespace "minecraft" d'un mod ne contient que des remplacements de textures du jeu : il est ignoré. Le jar du jeu fournit
    les modèles parents des mods ("minecraft:block/cube_all"), sans lesquels leurs planches d'UV ne seraient pas reconnues.
    """
    total = 0
    with zipfile.ZipFile(game_jar) as game:
        for jar_path in jars:
            with zipfile.ZipFile(jar_path) as jar:
                targets: dict[str, Path] = {}
                for name in jar.namelist():
                    match = MOD_TEXTURE.fullmatch(name)
                    if match and match[1] != "minecraft" and not INTERNAL.fullmatch(match[3]):
                        targets[name] = output_dir / match[1] / match[2] / f"{match[3]}.png"
                drop_numbered_families(targets)
                models = Models([jar, game])
                namespaces = {name.split("/")[1] for name in targets}
                uses = models.uses_by_texture(namespaces)
                total += extract_jar(jar, targets, {}, uses, mod=True, tinted=tinted_entries(targets, models, namespaces))[0]
    return total

def tinted_entries(targets: dict[str, Path], models: Models, namespaces: set[str]) -> frozenset[str]:
    """
    Textures qu'un mod teint au rendu : une face de modèle leur donne un tintindex (trèfle, mousse, myalite de Biomes O' Plenty...), elles
    portent le nom d'une telle texture, ou ce sont les calques d'un item dont le modèle porte le nom d'un modèle de bloc teint (l'item
    "hanging_prismarite" du bloc du même nom, teint par le même code sans tintindex dans son modèle). Pour celles qu'aucun modèle n'utilise,
    un mot de famille teintée (feuilles, herbe...) suffit.
    """
    tinted: set[str] = set()
    tinted_blocks: set[tuple[str, str]] = set()
    for ref in (r for r in models.entries if r.split(":", 1)[0] in namespaces):
        face_tinted = [texture_entry(u.texture) for u in models.uses(ref) if u.tint is not None and not u.layer]
        tinted.update(face_tinted)
        if face_tinted:
            tinted_blocks.add((ref.split(":", 1)[0], ref.rsplit("/", 1)[-1]))
    for ref in (r for r in models.entries if r.split(":", 1)[0] in namespaces and "/item/" in f"/{r.split(':', 1)[1]}"):
        if (ref.split(":", 1)[0], ref.rsplit("/", 1)[-1]) in tinted_blocks:
            tinted.update(texture_entry(layer) for layer in models.layers(ref))
    tinted_names = {(entry.split("/")[1], Path(entry).stem) for entry in tinted}
    return frozenset(
        name for name in targets
        if (name.split("/")[1], Path(name).stem) in tinted_names or TINTED_WORDS & set(Path(name).stem.split("_"))
    )

def drop_numbered_families(targets: dict[str, Path]) -> None:
    """
    Une famille numérotée d'au moins NUMBERED_FAMILY variantes (49 bouliers de Quark, 16 niveaux d'un illuminateur de Supplementaries) est une
    suite d'états quasi identiques, comme les frames de la montre : seule la première reste. Les stades de pousse, 8 au plus, restent tous.
    """
    families: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for name in targets:
        if match := re.fullmatch(r"(.+?)_?(\d+)", Path(name).stem):
            families.setdefault((str(Path(name).parent), match[1]), []).append((int(match[2]), name))
    for members in families.values():
        if len(members) >= NUMBERED_FAMILY:
            for _, name in sorted(members)[1:]:
                del targets[name]

def installed_versions() -> list[str]:
    """Versions du jeu avec leur jar, la plus récente d'abord. Tri naturel (26.3 > 26.2 > 1.21.11) avec les releases avant les snapshots."""
    if not GAME_VERSIONS.exists():
        return []
    return sorted((d.name for d in GAME_VERSIONS.iterdir() if (d / f"{d.name}.jar").exists()), key=version_key, reverse=True)

def game_jar(version: str) -> Path:
    return GAME_VERSIONS / version / f"{version}.jar"

def extract_mod_textures() -> None:
    console = Console()
    versions = installed_versions()
    if not versions:
        console.print("[red]✖ Aucune version du jeu installée : ses modèles servent de parents à ceux des mods.[/red]")
        return
    console.print(f"[bold green]Téléchargement de {len(VANILLA_LIKE_MODS)} mods depuis Modrinth...[/bold green]")
    jars = download_mods(VANILLA_LIKE_MODS, MODS_DIR / "jars")
    total = extract_mods(jars, game_jar(versions[0]), MOD_TEXTURES)
    console.print(f"\n[bold green]✔ Terminé ![/bold green] {total} textures de mods dans : [yellow]{MOD_TEXTURES.absolute()}[/yellow]")

def extract_mc_textures() -> None:
    console = Console()
    versions = installed_versions()

    if not versions:
        console.print(f"[yellow]⚠ Aucune version avec un .jar dans {GAME_VERSIONS}.[/yellow]")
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
    total, animated, tinted = extract_version(game_jar(choice), output_dir, clean_only)

    console.print(
        f"\n[bold green]✔ Terminé ![/bold green] {total} textures dont {animated} animées (première frame seulement) et {tinted} recolorées "
        f"dans : [yellow]{output_dir.absolute()}[/yellow]"
    )

if __name__ == "__main__":
    extract_mc_textures()
