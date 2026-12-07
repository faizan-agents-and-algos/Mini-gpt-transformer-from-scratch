"""
Project 3 (Heavy / Expert): Mini-GPT - Transformer Language Model from Scratch (PyTorch)

Khud implement kiya gaya:
  - Character-level tokenizer
  - Token + Positional embeddings
  - Multi-Head Causal Self-Attention (manual: Q, K, V, scaling, masking, softmax)
  - Feed-forward network, Residual connections, Pre-LayerNorm
  - AdamW + Warmup + Cosine LR schedule + Gradient clipping
  - Text generation (temperature + top-k sampling)
  - Perplexity, loss curves, attention heatmap

Dataset: Tiny Shakespeare (auto download), ya apni koi bhi input.txt rakh den.

Run:
    python mini_gpt.py                    # auto (GPU ho to bara model, warna chhota)
    python mini_gpt.py --max_iters 3000   # zyada training
    python mini_gpt.py --generate_only --prompt "ROMEO:"
"""
import os, math, time, argparse, urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


# ----------------------------------------------------------------- Model
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head, self.head_dim = n_head, n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)   # Q, K, V ek sath
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # Causal mask: har token sirf apne se pehle wale tokens ko dekh sakta hai
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size))
                             .view(1, 1, block_size, block_size))
        self.last_attn = None
        self.keep_attn = False

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Scaled dot-product attention: softmax(QK^T / sqrt(d)) V
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.keep_attn:
            self.last_attn = att.detach()
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual connection
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ----------------------------------------------------------------- Helpers
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="input.txt")
    p.add_argument("--max_iters", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--block_size", type=int, default=None)
    p.add_argument("--n_embd", type=int, default=None)
    p.add_argument("--n_head", type=int, default=None)
    p.add_argument("--n_layer", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval_interval", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--generate_only", action="store_true")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--seed", type=int, default=1337)
    a = p.parse_args()
    a.device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    # Preset: GPU par bara model, CPU par chhota
    gpu = a.device == "cuda"
    preset = dict(max_iters=5000, batch_size=64, block_size=256, n_embd=384, n_head=6,
                  n_layer=6, lr=6e-4, eval_interval=250) if gpu else \
             dict(max_iters=1500, batch_size=32, block_size=128, n_embd=128, n_head=4,
                  n_layer=4, lr=1e-3, eval_interval=100)
    for k, v in preset.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def load_text(path):
    if not os.path.exists(path):
        print("Dataset download ho raha hai...")
        urllib.request.urlretrieve(DATA_URL, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@torch.no_grad()
def estimate_loss(model, data, a, iters=20):
    model.eval()
    out = {}
    for name in ("train", "val"):
        losses = torch.zeros(iters)
        for i in range(iters):
            x, y = get_batch(data[name], a)
            losses[i] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


def get_batch(d, a):
    ix = torch.randint(len(d) - a.block_size - 1, (a.batch_size,))
    x = torch.stack([d[i:i + a.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + a.block_size + 1] for i in ix])
    return x.to(a.device), y.to(a.device)


def lr_at(it, a, warmup=100):
    if it < warmup:
        return a.lr * (it + 1) / warmup
    prog = (it - warmup) / max(1, a.max_iters - warmup)
    return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))   # cosine decay


def plot_attention(model, itos, stoi, device, text="To be, or not to be", path="results/attention_heatmap.png"):
    ids = torch.tensor([[stoi[c] for c in text if c in stoi]], device=device)
    blk = model.blocks[0].attn
    blk.keep_attn = True
    model.eval()
    model(ids)
    att = blk.last_attn[0].cpu()            # (heads, T, T)
    blk.keep_attn = False
    model.train()
    n = min(4, att.size(0))
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5))
    axes = [axes] if n == 1 else axes
    chars = [itos[i] if itos[i] != " " else "_" for i in ids[0].tolist()]
    for h, ax in enumerate(axes):
        ax.imshow(att[h], cmap="viridis")
        ax.set_title(f"Layer 1 - Head {h + 1}")
        ax.set_xticks(range(len(chars))); ax.set_xticklabels(chars, fontsize=6)
        ax.set_yticks(range(len(chars))); ax.set_yticklabels(chars, fontsize=6)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ----------------------------------------------------------------- Main
def main():
    a = get_args()
    torch.manual_seed(a.seed)
    os.makedirs("results", exist_ok=True)
    text = load_text(a.data)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join(itos[i] for i in l)

    data_all = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data_all))
    data = {"train": data_all[:n], "val": data_all[n:]}

    model = MiniGPT(len(chars), a.block_size, a.n_embd, a.n_head, a.n_layer, a.dropout).to(a.device)
    print(f"Device: {a.device} | Vocab: {len(chars)} | Characters: {len(text):,}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    if not a.generate_only:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
        hist = {"iter": [], "train": [], "val": []}
        best, t0 = float("inf"), time.time()
        for it in range(a.max_iters + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(it, a)
            if it % a.eval_interval == 0 or it == a.max_iters:
                l = estimate_loss(model, data, a)
                hist["iter"].append(it); hist["train"].append(l["train"]); hist["val"].append(l["val"])
                print(f"iter {it:5d} | train {l['train']:.4f} | val {l['val']:.4f} | "
                      f"val ppl {math.exp(l['val']):.2f} | {time.time() - t0:.0f}s")
                if l["val"] < best:
                    best = l["val"]
                    torch.save({"model": model.state_dict(), "args": vars(a), "chars": chars}, "results/best_model.pt")
            if it == a.max_iters:
                break
            x, y = get_batch(data["train"], a)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        plt.figure(figsize=(7, 4.5))
        plt.plot(hist["iter"], hist["train"], label="train")
        plt.plot(hist["iter"], hist["val"], label="validation")
        plt.xlabel("Iteration"); plt.ylabel("Cross-entropy loss"); plt.title("Mini-GPT Training Curve")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig("results/loss_curve.png", dpi=150); plt.close()
        with open("results/metrics.txt", "w") as f:
            f.write(f"Best validation loss: {best:.4f}\nBest validation perplexity: {math.exp(best):.2f}\n"
                    f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
        plot_attention(model, itos, stoi, a.device)
    else:
        ck = torch.load("results/best_model.pt", map_location=a.device)
        model.load_state_dict(ck["model"])

    # Text generation
    model.eval()
    start = torch.tensor([encode(a.prompt) or [0]], dtype=torch.long, device=a.device)
    out = decode(model.generate(start, 500)[0].tolist())
    print("\n----- Generated Text -----\n" + out + "\n--------------------------")
    with open("results/generated_sample.txt", "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
