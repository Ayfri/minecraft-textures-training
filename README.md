# mc-texture-flow

A small U-Net trained from scratch, in pure PyTorch, to generate 16x16 Minecraft block and item textures from their name. It uses flow matching, keeps the whole dataset in VRAM and trains in about five minutes on one consumer GPU.

## Usage

```bash
uv sync
uv run main.py        # menu: extract textures from your .minecraft jar, then train
uv run inference.py   # type a name ("emerald_sword"), get 8 variants in ./generated
uv run pyrefly check  # strict type check
```

Extraction reads `%APPDATA%/.minecraft/versions/<version>/<version>.jar` and writes `./textures/<version>/{block,item}`. Animated textures keep only their first frame. Training writes to `./output`:

- `model.pt`: EMA weights, model config and vocabulary, saved every 1000 steps and at the end.
- `previews/latest.png`: the tracked textures at the latest preview.
- `previews/evolution.png`: one row per preview, top to bottom, so the improvement reads at a glance.

In an interactive terminal the training shows a progress bar, the loss curve and the tracked textures drawn live with half-block characters. Without a terminal (pipe, CI, `plain=True`) it prints one timestamped line every 50 steps instead.

## Files

| File | Role |
| --- | --- |
| `extract_textures.py` | Dumps textures from a Minecraft jar. |
| `main.py` | Dataset loading, the CUDA-graph trainer, the launcher menu. |
| `model.py` | `FlowUNet`, the word `Vocab`, and the guided Euler `sample`. |
| `preview.py` | Tensor to RGBA PNG, sheets, and the terminal rendering of samples. |
| `inference.py` | Interactive generation from `output/model.pt`. |

## How it works

**Data.** Every texture is resized to 16x16 (nearest) and kept as RGBA in [-1, 1]. Alpha is binary and the color of transparent pixels is zeroed, so items keep real transparency. There is no VAE: the model works directly on pixels.

**Conditioning.** A texture is described by its folder and the words of its file name: `item/diamond_sword.png` becomes `["item", "diamond", "sword"]`. A small transformer encoder, trained together with the U-Net, turns these words into the context the U-Net cross-attends to. A name never seen in the dataset still works when its words are known (`emerald_sword`). Unknown words are ignored. One condition in ten is dropped during training so sampling can use classifier-free guidance.

**Flow matching.** With `x_t = (1 - t) * x0 + t * noise`, the network predicts the velocity `noise - x0`. Times are drawn from a logit-normal distribution. Sampling integrates the ODE from `t = 1` to `0` with Euler steps and guidance (default 3.0, 32 steps).

**Model.** A U-Net with 64/128/256 channels over 16, 8 and 4 pixels, two residual blocks per level and about 24M parameters. Each block adds self-attention over pixels and cross-attention over words, except at full resolution where attention costs the most and brings almost nothing on 16x16.

**Training step.** The batch is indexed straight out of VRAM. The whole step (batch sampling, forward, backward, gradient clipping, fused AdamW, EMA) is one CUDA graph, so nothing returns to the CPU: the learning rate, the EMA decay and the step counter are GPU tensors and the loss accumulates on the GPU. The model goes through `torch.compile` first, which needs Triton (the `triton-windows` wheel on Windows, shipped with torch on Linux). Without Triton it runs eagerly, still inside the graph.

**Time budget.** `max_minutes` (default 5) caps the run. The speed is measured over the first 200 steps and the step count, which the cosine schedule needs, is derived from it. Compilation and graph capture happen before the clock starts.

## Performance

Measured on an RTX 4060 Ti 16 GB that also drives the desktop, batch 128, bf16 autocast, so timings carry some noise.

| Setup | ms/step | Notes |
| --- | --- | --- |
| Eager | ~200 | Thousands of kernel launches per step. |
| `torch.compile` only | ~115-170 | Bound by the CPU launching kernels, the GPU computes ~50 ms of it. |
| Compile + `reduce-overhead` graphs | ~52 | Forward and backward graphed, optimizer and EMA still launched one by one. |
| Compile + whole step in one graph | ~40 (24-25 it/s) | Current setup. 1375 steps in 61 s. |

The first three rows were measured on the same model with attention at every level, the last row on the current model without full-resolution attention, so the final gain is not purely the graph. Logging every step instead of every 50 forces a GPU sync each time and costs 10-25% (19-22 it/s).

After one minute (1375 steps) items are already recognizable. At 4000 steps a name absent from the game, `emerald_sword`, comes out as a coherent emerald sword. Variants of the same prompt are close to each other, so diversity is low.
