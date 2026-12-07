import numpy as np
import torch
from PIL import Image
from rich.style import Style
from rich.text import Text

TRANSPARENT_BG = (40, 40, 40)

def to_images(samples: torch.Tensor) -> list[Image.Image]:
    """Convertit des échantillons [-1, 1] (N, 4, H, W) en PNG RGBA : alpha binaire, couleur des pixels transparents à zéro."""
    pixels = ((samples + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    pixels[..., 3] = np.where(pixels[..., 3] >= 128, 255, 0)
    pixels[..., :3] *= pixels[..., 3:] // 255
    return [Image.fromarray(p, "RGBA") for p in pixels]

def sheet(images: list[Image.Image], scale: int) -> Image.Image:
    """Aligne les images sur une ligne, agrandies en nearest pour rester lisibles."""
    size = images[0].width
    row = Image.new("RGBA", (size * len(images), size))
    for i, image in enumerate(images):
        row.paste(image, (i * size, 0))
    return row.resize((row.width * scale, row.height * scale), Image.Resampling.NEAREST)

def terminal_view(images: list[Image.Image], labels: list[str]) -> Text:
    """Dessine les images dans le terminal : un demi-bloc ▀ porte deux pixels (couleur du haut en texte, du bas en fond)."""
    size = images[0].width
    cell_width = size + 2
    text = Text()

    def color(pixel: np.ndarray) -> str:
        r, g, b = pixel[:3] if pixel[3] else TRANSPARENT_BG
        return f"rgb({r},{g},{b})"

    arrays = [np.array(image) for image in images]
    for y in range(0, size, 2):
        for pixels in arrays:
            for x in range(size):
                text.append("▀", Style(color=color(pixels[y, x]), bgcolor=color(pixels[y + 1, x])))
            text.append("  ")
        text.append("\n")

    for label in labels:
        text.append(label[:size].ljust(cell_width), style="dim")
    return text
