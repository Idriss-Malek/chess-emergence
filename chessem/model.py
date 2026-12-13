"""Small decoder-only transformer in the Qwen3 style (RMSNorm, RoPE, QK-norm, SwiGLU).

Training uses fused scaled-dot-product attention with a block-diagonal causal mask,
so packed games never attend to each other. Analysis calls (`return_attn`,
`attn_override`, `return_resid`) compute attention explicitly so attention maps can be
read out or replaced per head. The oracle bias adds a constant to chosen attention
logits of chosen heads (Baherwani et al., 2026, Sec. 3 interventions).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import EMBED_VOCAB

# Default device for scripts: the GPU when there is one, else the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast(device=DEVICE):
    """bf16 autocast on GPUs with native bf16 (A100, H100); full precision elsewhere
    (CPU, Apple GPUs, older GPUs such as the T4)."""
    dev = torch.device(device).type
    on = False
    if dev == "cuda":
        try:
            on = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # torch < 2.4
            on = torch.cuda.get_device_capability()[0] >= 8
    return torch.autocast("cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=on)


@dataclass
class ModelConfig:
    """Model hyperparameters, saved in every checkpoint."""
    n_layer: int = 6
    d_model: int = 256
    n_head: int = 2
    mlp_ratio: float = 8 / 3  # SwiGLU with 8/3 d hidden matches a 4 d GELU MLP in parameters
    max_len: int = 1024
    vocab: int = EMBED_VOCAB
    rope_base: float = 10000.0
    oracle_bias: float = 0.0  # added to oracle-marked attention logits
    oracle_heads: int = 1  # number of heads per layer (from head 0) that receive the bias

    @property
    def d_head(self) -> int:
        """Width of one attention head."""
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        """The fields as a plain dict, as stored in checkpoints."""
        return asdict(self)


class RMSNorm(nn.Module):
    """RMS normalization with a learned scale."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """Normalize over the last dimension."""
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_tables(d_head: int, max_len: int, base: float):
    """Cosine and sine tables of the rotary embeddings, each of shape (max_len, d_head / 2)."""
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
    ang = torch.outer(torch.arange(max_len).float(), inv)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, Dh); cos/sin: (T, Dh/2). Rotates interleaved halves."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    """Multi-head self-attention with QK-norm and rotary embeddings; the caller supplies the
    mask."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_head)
        self.k_norm = RMSNorm(cfg.d_head)

    def forward(self, x, cos, sin, mask, explicit=False, override=None):
        """mask: bool (B, 1, T, T) allowed-attention mask, or an additive float mask
        (B, H, T, T). override: optional (B, H, T, T) attention probabilities whose
        non-NaN heads replace the computed ones. Returns (out, attn or None)."""
        B, T, _ = x.shape
        H, Dh = self.cfg.n_head, self.cfg.d_head
        q, k, v = self.qkv(x).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        attn = None
        if not explicit:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(Dh)
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.float()
            attn = scores.softmax(-1)
            if override is not None:
                keep = torch.isnan(override)
                attn = torch.where(keep, attn, override.float())
            y = (attn.to(v.dtype) @ v)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.proj(y), attn


class MLP(nn.Module):
    """SwiGLU feed-forward layer; the hidden width is rounded to a multiple of 16."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(round(cfg.mlp_ratio * cfg.d_model / 16)) * 16
        self.gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        """Return down(silu(gate) * up)."""
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    """Pre-norm transformer block: attention, then the MLP, each with a residual connection."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask, explicit=False, override=None):
        """Return the block output and the attention map (None unless `explicit`)."""
        a, attn = self.attn(self.ln1(x), cos, sin, mask, explicit, override)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, attn


class ChessGPT(nn.Module):
    """Decoder-only transformer over move tokens, trained to predict the next token."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)
        cos, sin = rope_tables(cfg.d_head, cfg.max_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self, non_embedding: bool = True) -> int:
        """Number of parameters, without the embedding table by default."""
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if non_embedding else n

    def build_mask(self, doc_ids, oracle=None):
        """Block-diagonal causal mask from per-token document ids (B, T); positions with
        doc id < 0 (padding) attend only to themselves. With `oracle` (B, T, T) bool and
        a nonzero oracle_bias, returns an additive float mask with the bias on the first
        `oracle_heads` heads."""
        B, T = doc_ids.shape
        causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
        same = doc_ids[:, :, None] == doc_ids[:, None, :]
        allowed = same & causal
        allowed |= torch.eye(T, dtype=torch.bool, device=doc_ids.device)
        allowed = allowed[:, None]  # (B, 1, T, T)
        if oracle is None or self.cfg.oracle_bias == 0:
            return allowed
        H = self.cfg.n_head
        add = torch.zeros(B, H, T, T, device=doc_ids.device, dtype=torch.bfloat16
                          if torch.is_autocast_enabled() else torch.float32)
        add.masked_fill_(~allowed.expand(B, H, T, T), float("-inf"))
        nh = min(self.cfg.oracle_heads, H)
        add[:, :nh] += (oracle & allowed[:, 0])[:, None].to(add.dtype) * self.cfg.oracle_bias
        return add

    def forward(self, idx, doc_ids=None, oracle=None, return_attn=False, return_resid=False,
                attn_override=None):
        """idx: (B, T) tokens. doc_ids: (B, T) document id per token (default: one
        document per row). attn_override: {layer: (B, H, T, T) with NaN for heads to
        keep}. Returns logits, plus a dict with 'attn' (list per layer) and 'resid'
        (list of n_layer + 1 residual streams) when requested."""
        B, T = idx.shape
        if doc_ids is None:
            doc_ids = torch.zeros_like(idx)
        mask = self.build_mask(doc_ids, oracle)
        explicit = return_attn or attn_override is not None
        x = self.embed(idx)
        attns, resid = [], [x] if return_resid else None
        for li, blk in enumerate(self.blocks):
            ov = attn_override.get(li) if attn_override else None
            x, a = blk(x, self.rope_cos, self.rope_sin, mask, explicit, ov)
            if return_attn:
                attns.append(a)
            if return_resid:
                resid.append(x)
        logits = F.linear(self.ln_f(x), self.embed.weight)
        if not (return_attn or return_resid):
            return logits
        return logits, {"attn": attns, "resid": resid}


def load_model(path, device=DEVICE, dtype=torch.float32) -> ChessGPT:
    """Load a training checkpoint into a ChessGPT in eval mode on `device`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    model = ChessGPT(cfg)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return model.to(device=device, dtype=dtype).eval()
