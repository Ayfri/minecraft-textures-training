# mc-texture-flow

Type a name, get a 16x16 Minecraft texture. None of the textures below exist in the game: the model builds `amethyst_pickaxe` or `diamond_bricks` out of words it learned from the real ones, and guesses words no texture uses (`katana`, `spade`) from their meaning.

![30 textures generated from names that don't exist in Minecraft](docs/showcase.png)

It's a 25M-parameter U-Net trained from scratch with flow matching, in plain PyTorch, straight on pixels. On an RTX 4060 Ti a full training takes under 3.5 minutes on the game's textures alone, or 11 minutes with 9000 more from vanilla-style mods. Generating 8 variants of a name takes 51 ms.

## Quick start

```bash
uv sync
uv run main.py        # 1: extract the textures from your Minecraft jar, 4: download mod textures (optional), 2: train
uv run inference.py   # type a name ("emerald_sword"), get 8 variants in ./generated
```

**Live site.** `uv run serve.py` loads the model behind a small API, and `cd showcase && bun install && bun run dev` opens a page that redraws 4 item and 4 block variants as you type: 200 ms of debounce, then about 65 ms per request, 5 of them to look up the word vectors. The `showcase` task in `.vscode/tasks.json` starts both. Click a texture to download its 16x16 PNG.

Requirements: an NVIDIA GPU, and Minecraft installed on Windows (extraction reads `%APPDATA%/.minecraft/versions/<version>/<version>.jar`). The `triton-windows` wheel lets `torch.compile` fuse the kernels; without Triton the model runs eagerly.

Training writes `output/model.pt` (the best checkpoint) and `output/previews/evolution.png`, one row of tracked textures per preview, so you can watch them sharpen. In a terminal it also draws the samples live with half-block characters.

## The interesting part: a name is not an ID

`item/diamond_sword.png` becomes the words `item diamond sword`. A small transformer, trained with the U-Net, turns them into what the U-Net cross-attends to. So `emerald_sword` works as long as "emerald" and "sword" each appear somewhere in the data.

The catch: with 1900 textures, a full name is almost a unique key, and the easy way to lower the loss is to memorize which key maps to which image. Trained naively for 5 minutes, the model gets worse when you give it the right name of a texture it never saw than when you give it no name at all. Three changes fix that:

- **Word dropout.** During training each word except `item`/`block` disappears 15% of the time, so "diamond" has to mean something on its own.
- **Early stopping.** 5% of the game's textures are held out. The loss on them bottoms out long before the training loss does, so the trainer keeps the best checkpoint and stops after 1500 steps without improvement.
- **More data.** 26 vanilla-style mods add about 8300 textures and grow the vocabulary from about 720 to about 2100 words.

Measured on 100 textures held out of training, with a 5 minute cap and one run each:

| Setup | Held-out loss | Right name vs empty name |
| --- | --- | --- |
| Plain training | 0.362 | +78%, the name hurts |
| Word dropout + early stopping | 0.161 | -24% |
| + residual branches initialized at zero | 0.157 | -26% |
| + mod textures | 0.140 | -28% |

The price is fidelity on the textures it trained on: drawing a known name back, the pixel error goes from 0.003 with plain training to 0.031, and 0.050 with mods after 5 minutes. With mods the game's textures are only about 17% of the batches, so a mods run gets 15 minutes and stops by itself around 11 (validation loss 0.112, against 0.133 at 5 minutes).

## Words it never saw

Each word enters the transformer as a frozen vector from [Model2Vec](https://github.com/MinishLab/model2vec)'s `potion-base-32M` (a 125 MB table of static word embeddings, downloaded once), projected, plus a correction learned for each training word that starts at zero. A word no texture uses keeps its vector: `spade` lands near `shovel`, `katana` near `sword`.

To measure it, one word of each held-out name is swapped for a synonym no training name uses (`diamond_shovel` becomes `diamond_spade`, 52 names). With the word dropped in place the score is 0%, with the real word 100%. As a control, the same slot gets an unrelated word (`telephone`) or a made-up one (`zorblax`):

| 5 min runs | Held-out loss | Synonym | `telephone` | `zorblax` |
| --- | --- | --- | --- | --- |
| Game only, before (2 seeds) | 0.1689, 0.1675 | 0%, -1% | 0% | 0% |
| Game only, word vectors (2 seeds) | 0.1666, 0.1617 | 24%, 17% | -24%, -3% | -49%, -50% |
| With mods, before | 0.1439 | 0% | 0% | 0% |
| With mods, word vectors | 0.1447 | 19% | -27% | -15% |

A synonym closes about a fifth of the gap to the real word, and the held-out loss stays within seed noise. The flip side: a typo or an unrelated word isn't ignored anymore and pulls the texture its own way. Training speed is unchanged (38.9 ms per step both ways, 10 windows of 100 steps).

The vector table matters. Among Model2Vec models, `potion-base-32M` and `M2V_base_glove` place single words best (`katana` next to `sword`, `weapon`, `blade`), but GloVe maps 217 of the 2014 dataset words to one shared unknown token (`netherite`, `deepslate`), where potion splits them into pieces (`nether` + `ite`). The newer `blink-8M` is tuned for search and places single words worse (`katana` next to `knife`, `spear`, `kapok`).

Two things that didn't help, measured the same way: adding category words from the jars' item tags (`flower` for `poppy`, 897 textures) to training names, and training the correction off 30% of the time so words lean more on their vectors. Neither moved the held-out loss or the synonym score beyond the noise between seeds. The jars' English names (`lang/en_us.json`) almost never add a word the texture name doesn't already have.

## Data

**Game textures.** Only `block/` and `item/`, 1881 textures:

- Animations keep their first frame.
- Textures the game colors at render time ship gray in the jar (grass, leaves, redstone dust, water, leather...). Extraction bakes in their default color, read from the jar's own data: item tint definitions, the grass colormap, and a short table checked against the game code for blocks without a tinted item.
- Items drawn in several layers are written as the player sees them: a potion is its tinted liquid under the bottle, not an empty bottle, and leather armor gets its buttons back. That covers 11 items, found in the item models.
- No `speed_potion` texture exists: the game tints one liquid with the effect's color. Extraction generates them from the 40 effect colors of the game code: the 20 brewable effects as potion, splash, lingering and tipped arrow (`speed_splash_potion`, `poison_tipped_arrow`...), the others as a plain potion, 100 textures in all.
- Anything that isn't a whole block or item is skipped: mining cracks, debug textures, overlay and glow layers, particles, open bundle pieces, and 144 clock, compass and light frames that would make those items 7% of the dataset.
- **UV sheets** are skipped too (137 textures). A lantern's texture isn't a lantern but its glass, roof and handle laid out side by side, and its model samples each piece for a different face. Reading the models, a texture is a sheet when no use shows most of it: either an explicit UV moves pieces around (lanterns, chains, signs), or it splits into separate pieces. A drawing that several elements cut along its own layout, like the top of a cauldron, adds back up and stays.

**Mod textures** (menu option 4). Downloads the latest release of Create, Quark, Farmer's Delight, Blockus, Biomes O' Plenty and 21 others from Modrinth, and keeps their 16x16 block and item textures, 8491 of them. On top of the game's filters (with mod models resolved against the game's for their parents):

- Gray textures the mod tints in its code are dropped, since their color can't be read: a model face gives them a `tintindex`, they share the name of such a texture, or they belong to the item of a tinted block (`clover`, `prismarite`, leaf litters).
- So are empty-slot icons, `null` placeholders (the magenta checkerboard), and numbered series of 10 or more near-identical states, of which only the first stays (49 Quark abacuses, 16 levels of a redstone illuminator).

Many of these mods are All Rights Reserved and Supplementaries forbids AI training, so this is for local use only.

**Duplicates.** Loading keeps a single copy of textures identical pixel for pixel, transparency ignored, and drops empty files: 14 in the game (`obsidian` and `enchanting_table_bottom` are the same image) and 153 in the mods, copies of game textures included (17 `firefly_bottle` colors are the same drawing). The game's copy wins over a mod's, then the shortest name. That leaves 1867 game textures and 8338 mod textures, plus one empty `block/air` so the model learns what nothing looks like.

## How it works

- **Pixels.** RGBA in [-1, 1], 16x16, no VAE. Alpha is binary and transparent pixels are zeroed, so items keep real transparency.
- **Flow matching.** With `x_t = (1 - t) * x0 + t * noise` the network predicts the velocity `noise - x0`, with logit-normal times. Sampling takes 16 Euler steps. Classifier-free guidance (3.0) only runs for `t` in [0.2, 0.8] ([Kynkäänniemi et al. 2024](https://arxiv.org/abs/2404.07724)), with a single conditional pass elsewhere. That's 40% of the compute of 32 fully guided steps, with more varied invented names.
- **Words.** Each word is a frozen 512-dim Model2Vec vector, projected to 256, plus a learned per-word correction initialized at zero, then two transformer layers. Unknown words get id 1 and no correction.
- **U-Net.** 64/128/256 channels over 16, 8 and 4 pixels, two residual blocks per level. Self-attention over pixels and cross-attention over words everywhere except full resolution, where they cost the most for almost nothing. The last layer of each residual branch starts at zero.
- **One CUDA graph per training step.** The dataset lives in VRAM, and batch sampling, word dropout, forward, backward, clipping, fused AdamW and EMA all replay as a single graph. Learning rate, EMA decay and step counter are GPU tensors, so nothing returns to the CPU between log lines.
- **One CUDA graph for sampling.** The 16 steps with guidance replay at once, and the EMA weights are read live, so training previews cost 50 ms.
- **Time budget.** `max_minutes` caps the run. The cosine schedule needs a total step count, which is re-planned every 50 steps from the measured speed, previews included.

## Speed

RTX 4060 Ti 16 GB that also drives the desktop, batch 128, bf16.

| Training step run as | ms/step |
| --- | --- |
| Eager PyTorch | ~200 |
| `torch.compile` | ~115-170, the CPU can't launch kernels fast enough |
| Compile + graphed forward and backward | ~52 |
| Compile + whole step in one graph | ~40 (25-26 it/s) |

The first three were measured with attention at full resolution too. Batch 256 or 512 only moves 3-6% more samples per second, and `max-autotune` saves 4.5% per step for a 15 minute first compilation.

| Sampling 8 variants | ms |
| --- | --- |
| Eager, 32 guided steps | ~1700 |
| One graph, 32 guided steps | 114 |
| One graph, 16 steps, guidance on [0.2, 0.8] | 51 |

## Limits

- Ores (`oak_ore`, `crimson_ore`) come out as noisy speckles, and some logs too dark.
- The variants of one name stay close to each other.
- One word sometimes wins over the other: `redstone_apple` is just a red apple.
- A word the model never saw only gets about a fifth of the effect of a real training word, and a typo pulls the texture toward whatever the misspelled word means.
- Weight decay 0.05 brings no measurable gain. Horizontal flips of block textures lower the held-out loss to 0.301 but make the model draw known textures mirrored. PyTorch's Muon optimizer can't be captured in a CUDA graph.

## Files

| File | Role |
| --- | --- |
| `extract_textures.py` | Game and mod texture extraction, recoloring, filtering, Modrinth downloads. |
| `main.py` | Dataset loading, the graphed trainer with validation and early stopping, the menu. |
| `model.py` | `FlowUNet`, the word `Vocab`, the graphed `Sampler`. |
| `inference.py` | Interactive generation from `output/model.pt`. |
| `serve.py` | Generation API for the live site, standard library only. |
| `showcase/` | The live site: Vite, TypeScript, no framework. |
| `preview.py` | PNG conversion, sheets, terminal rendering. |

`uv run pyrefly check` runs the strict type check.
