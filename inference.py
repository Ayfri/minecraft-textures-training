import json
import re
import sys
from pathlib import Path
from uuid import uuid4

import torch
from diffusers import DiffusionPipeline, EulerDiscreteScheduler
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from safetensors.torch import load_file

# Hors de ./textures, qui ne contient que les dumps de Minecraft utilisés pour l'entraînement.
generate_folder = Path("./generated")

def generate_texture():
    console = Console()
    console.print(Panel.fit("[bold cyan]Inference V4 (Fix Types & Keys)[/bold cyan]", border_style="blue"))

    # Config
    model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    lora_path = Path("./output_lora")
    lora_file = lora_path / "adapter_model.safetensors"

    if not lora_file.exists():
        console.print(f"[red]❌ LoRA introuvable : {lora_file}[/red]")
        sys.exit(1)

    generate_folder.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load Pipeline (FP16)
    console.print("Loading base model...")
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    ).to(device)

    # 2. VAE Fix (Indispensable pour textures MC) -> Force float32
    pipe.vae.to(dtype=torch.float32)

    # 3. Scheduler
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    # 4. Chargement LoRA MANUEL (Car format PEFT non reconnu auto)
    console.print(f"Loading LoRA weights manually from [bold blue]{lora_path}[/bold blue]...")

    try:
        # On charge le fichier brut
        state_dict = load_file(lora_file)

        # On renomme les clés pour que Diffusers comprenne que c'est pour l'UNet
        LORA_PREFIX_UNET = "unet"
        modified_state_dict = {}

        keys_fixed = 0
        for key, value in state_dict.items():
            # Les LoRA PEFT commencent souvent par "base_model.model"
            new_key = key.replace("base_model.model.", "")

            # Si la clé ne commence pas déjà par "unet", on l'ajoute
            if not new_key.startswith("unet."):
                new_key = f"{LORA_PREFIX_UNET}.{new_key}"

            modified_state_dict[new_key] = value
            keys_fixed += 1

        # Diffusers déduit alpha = rank depuis les poids seuls : on applique le vrai ratio alpha/rank de l'entraînement.
        adapter_config = json.loads((lora_path / "adapter_config.json").read_text())
        lora_scale = adapter_config["lora_alpha"] / adapter_config["r"]

        # On injecte le dictionnaire corrigé
        pipe.load_lora_weights(modified_state_dict, adapter_name="minecraft")
        pipe.set_adapters(["minecraft"], adapter_weights=[lora_scale]) # Active le LoRA

        console.print(f"[green]✔ {keys_fixed} clés LoRA chargées et mappées sur l'UNet[/green]")

    except Exception as e:
        console.print(f"[red]⚠ Erreur chargement LoRA: {e}[/red]")
        sys.exit(1)

    while True:
        name = Prompt.ask("\nTexture name (ex: 'diamond_sword')", default="diamond_ore")
        if name.lower() in ["q", "exit"]: break

        default_prompt = "pixel art, minecraft style, flat texture"
        if "grass" in name or "slime" in name: default_prompt += ", green color"

        custom = Prompt.ask("Prompt details", default=default_prompt)
        full_prompt = f"mc_{name}, {custom}"

        console.print(f"Generating: [italic]{full_prompt}[/italic]...")

        with torch.no_grad():
            # CRASH FIX: On demande les LATENTS (pas l'image)
            latents = pipe(
                prompt=full_prompt,
                negative_prompt="3d, realistic, blurry, shadows, photo, detailed, anti-aliasing, noise, grain",
                num_inference_steps=25,
                guidance_scale=7.0,
                width=512,
                height=512,
                output_type="latent" # <--- Vital
            ).images

            # On convertit les latents (float16) en float32 pour le VAE
            latents = latents.to(dtype=torch.float32)

            # On décode manuellement avec le VAE float32
            image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]

            # On transforme en image PIL finale
            image = pipe.image_processor.postprocess(image, output_type="pil")[0]

        # 5. Save & Downscale
        base_name = f"gen_{re.sub(r'\W+', '_', name)}_{uuid4().hex[:6]}"

        # Sauvegarde HD
        image.save(generate_folder / f"{base_name}_hd.png")

        # Sauvegarde Pixel Art (16x16)
        pixel_art = image.resize((16, 16), resample=Image.Resampling.NEAREST)
        pixel_art.save(generate_folder / f"{base_name}_16x.png")
        console.print(f"[bold green]✨ Saved:[/bold green] {base_name}_16x.png")

if __name__ == "__main__":
    generate_texture()
