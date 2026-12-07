# Mini-GPT: Transformer Language Model from Scratch (PyTorch)

A character-level, GPT-style **decoder-only Transformer** built from scratch in PyTorch. The attention mechanism, Transformer blocks, training loop, LR schedule and text generation are all implemented manually (no pre-built Transformer or Hugging Face models).

## Features
- Multi-head **causal self-attention** (manual Q/K/V, scaled dot-product, causal masking)
- Token + learned positional embeddings
- Pre-LayerNorm Transformer blocks with residual connections and GELU feed-forward
- Weight tying between embedding and output layer
- AdamW optimizer, linear warmup + cosine learning-rate decay, gradient clipping
- Validation loss and **perplexity** tracking, best-checkpoint saving
- Text generation with **temperature** and **top-k** sampling
- Attention heatmap visualization

## Dataset
Tiny Shakespeare (about 1.1M characters, 65 unique characters). It is included as `input.txt` and downloaded automatically if missing.

## Architecture (GPU preset)
| Setting | Value |
|---|---|
| Layers | 6 |
| Attention heads | 6 |
| Embedding size | 384 |
| Context length | 256 |
| Parameters | about 10.7M |

A smaller preset is selected automatically on CPU.

## How to Run
```bash
pip install -r requirements.txt
python mini_gpt.py                                  # train + generate
python mini_gpt.py --max_iters 3000                 # custom training length
python mini_gpt.py --generate_only --prompt "ROMEO:" # generate from saved model
```
Training on a free Google Colab GPU (T4) is recommended.

## Results
Add your own numbers here after running (see `results/metrics.txt`):

| Metric | Value |
|---|---|
| Best validation loss | _fill in_ |
| Validation perplexity | _fill in_ |
| Parameters | _fill in_ |

Outputs saved in `results/`: `loss_curve.png`, `attention_heatmap.png`, `generated_sample.txt`, `metrics.txt`.

## Tech Stack
Python, PyTorch, Matplotlib
