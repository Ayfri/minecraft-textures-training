# mc-texture-flow

A small U-Net trained from scratch, in pure PyTorch, to generate 16x16 Minecraft block and item textures from their name. It uses flow matching, keeps the whole dataset in VRAM and trains in a few minutes on one consumer GPU.

## Usage

```bash
uv sync
uv run main.py        # menu: extract textures from your .minecraft jar, optionally download mod textures, then train
uv run inference.py   # type a name ("emerald_sword"), get 8 variants in ./generated
uv run pyrefly check  # strict type check
```

Extraction reads `%APPDATA%/.minecraft/versions/<version>/<version>.jar` and writes `./textures/<version>/{block,item}`:

- Animated textures keep only their first frame.
- Grayscale textures that the game tints at render time (grass, leaves, redstone dust, water, stems, leather, potions...) are written with their default color. The colors come from the jar: the `tints` of the item definitions, the grass colormap, and a short table for the blocks without a tinted item.
- Textures that are not a complete block or item are skipped: mining cracks, debug textures, overlay layers, open bundle parts, and the clock, compass and light frames after `_00` (144 near-duplicates).

Menu option 4 downloads the latest release of 26 mods with a vanilla-like style (Create, Quark, Farmer's Delight, Blockus, Biomes O' Plenty...) from Modrinth into `./mods/jars`, and extracts their 16x16 block and item textures into `./mods/textures/<mod>` (9024 textures, 6 s once downloaded). Gray textures of the families the game tints (leaves, grass, stems...) are skipped, since mods ship them gray like the game does. The training wizard then offers to add them, and loading drops the 43 that are pixel copies of a game texture. Many of these textures are All Rights Reserved, and Supplementaries forbids AI training in its license: this option is for local training only.

Training writes to `./output`:

- `model.pt`: the EMA weights with the best validation loss, the model config and the vocabulary.
- `previews/latest.png`: the tracked textures at the latest preview.
- `previews/evolution.png`: one row per preview, top to bottom, so the improvement reads at a glance.

In an interactive terminal the training shows a progress bar, the loss curve, the best validation loss and the tracked textures drawn live with half-block characters. Without a terminal (pipe, CI, `plain=True`) it prints one timestamped line every 50 steps instead.

## Files

| File | Role |
| --- | --- |
| `extract_textures.py` | Dumps textures from a Minecraft jar, recolors the tinted ones, skips the internal ones. Downloads and extracts mod textures. |
| `main.py` | Dataset loading (with or without mods), the CUDA-graph trainer with validation, the launcher menu. |
| `model.py` | `FlowUNet`, the word `Vocab`, and the graphed, guided `Sampler`. |
| `preview.py` | Tensor to RGBA PNG, sheets, and the terminal rendering of samples. |
| `inference.py` | Interactive generation from `output/model.pt`. |

## How it works

**Data.** Every texture is resized to 16x16 (nearest) and kept as RGBA in [-1, 1]. Alpha is binary and the color of transparent pixels is zeroed, so items keep real transparency. There is no VAE: the model works directly on pixels.

**Conditioning.** A texture is described by its folder and the words of its file name: `item/diamond_sword.png` becomes `["item", "diamond", "sword"]`. A small transformer encoder, trained together with the U-Net, turns these words into the context the U-Net cross-attends to. A name never seen in the dataset still works when its words are known (`emerald_sword`). Unknown words are ignored. During training one condition in ten is dropped entirely, so sampling can use classifier-free guidance, and each word except the folder is dropped with probability 0.15, so a full name can't act as the id of one memorized texture.

**Flow matching.** With `x_t = (1 - t) * x0 + t * noise`, the network predicts the velocity `noise - x0`. Times are drawn from a logit-normal distribution. Sampling integrates the ODE from `t = 1` to `0` in 16 Euler steps. Guidance (default 3.0) only applies for `t` in [0.2, 0.8] ([Kynkäänniemi et al. 2024](https://arxiv.org/abs/2404.07724)), elsewhere one conditional pass is enough. That costs 40% of 32 fully guided steps, with the same fidelity on known names and more varied invented ones. The whole sampling loop is one CUDA graph.

**Model.** A U-Net with 64/128/256 channels over 16, 8 and 4 pixels, two residual blocks per level and about 24M parameters. Each block adds self-attention over pixels and cross-attention over words, except at full resolution where attention costs the most and brings almost nothing on 16x16. The last layer of every residual branch and the output layer start at zero, so each block starts as the identity.

**Training step.** The batch is indexed straight out of VRAM. The whole step (batch sampling, word dropout, forward, backward, gradient clipping, fused AdamW, EMA) is one CUDA graph, so nothing returns to the CPU: the learning rate, the EMA decay and the step counter are GPU tensors and the loss accumulates on the GPU. The model goes through `torch.compile` first, which needs Triton (the `triton-windows` wheel on Windows, shipped with torch on Linux). Without Triton it runs eagerly, still inside the graph.

**Validation and early stopping.** 5% of the game textures are held out (never mod textures, so the game's style decides when to stop). Every 200 steps the EMA is scored on them, with fixed noise at 10 fixed times. The best one is saved, and the run stops after 1500 steps without improvement. With about 2000 textures the model starts memorizing early: on textures it never saw, the loss bottoms out around step 3000 and then climbs back while the training loss keeps falling.

**Time budget.** `max_minutes` (default 5) caps the run. The step count, which the cosine schedule needs, is re-planned at every log window from the average speed so far, previews and saves included. Compilation and graph capture happen before the clock starts.

## Performance

Measured on an RTX 4060 Ti 16 GB that also drives the desktop, batch 128, bf16 autocast, so timings carry some noise.

| Training setup | ms/step | Notes |
| --- | --- | --- |
| Eager | ~200 | Thousands of kernel launches per step. |
| `torch.compile` only | ~115-170 | Bound by the CPU launching kernels, the GPU computes ~50 ms of it. |
| Compile + `reduce-overhead` graphs | ~52 | Forward and backward graphed, optimizer and EMA still launched one by one. |
| Compile + whole step in one graph | ~40 (25-26 it/s) | Current setup. |

The first three rows were measured on the same model with attention at every level, the last row on the current model without full-resolution attention, so the final gain is not purely the graph. Logging every step instead of every 50 forces a GPU sync each time and costs 10-25%. Batch 256 and 512 only move 6% and 3% more samples per second, and `max-autotune` saves 4.5% per step for a ~15 min first compilation, so neither is used.

| Sampling 8 variants | ms | Notes |
| --- | --- | --- |
| Eager, 32 guided steps | ~1700 | Kernel launches dominate. |
| One CUDA graph, 32 guided steps | 114 | Bit-identical output. Compiling it as well saves 40 ms more for 2 min of compilation. |
| One CUDA graph, 16 steps, guidance on [0.2, 0.8] | 51 | Current sampler. |

## Generalization

Measured with 100 textures held out of training, whose words all appear in other textures, after 5 min of training (one run each). The held-out loss is the flow matching loss on those 100 textures; "without name" gives them an empty condition.

| Variant | Held-out loss | Without name | Training loss |
| --- | --- | --- | --- |
| Before: 32 guided steps, plan made once | 0.346 | 0.197 | 0.017 |
| + word dropout 0.15 | 0.210 | 0.203 | 0.033 |
| + early stopping (best step, ~3000) | 0.144 | | 0.074 |

On the filtered, recolored dataset (same 100 held-out textures, one run each):

| Setup | Held-out loss | Without name | Steps run (best) |
| --- | --- | --- | --- |
| Before | 0.362 | 0.203 | 7200 in 300 s (last) |
| Word dropout + early stopping | 0.161 | 0.212 | 4000 in 159 s (2400) |
| + zero-initialized branches | 0.157 | 0.212 | 4000 (2400) |
| + 8981 mod textures | 0.140 | 0.195 | 7373 in 300 s (last, still improving) |

Known textures come out less exact in exchange: pixel error 0.031 on training names with zero-init and 0.050 with mods, against 0.003 before. With mods the model sees the game's textures in only 16% of the batches, so it needs a longer budget: the wizard gives a mods run 15 minutes, and early stopping ends it around 11 minutes (16400 steps, validation loss 0.114 against 0.133 at 5 minutes).

Without word dropout, giving the name of an unseen texture makes the prediction worse than giving no name at all: the name points to a memorized texture. On the old setup, zero-initialized branches (0.381 against 0.367) and weight decay 0.05 (0.362) brought no measurable gain. On the current one zero-init gains 2.5%, close to the noise between two seeds. Horizontal flips of block textures lowered the held-out loss to 0.301 but made the model draw known textures mirrored (8x the pixel error on training names), since nothing tells it whether a sample was flipped.
