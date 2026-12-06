"""Self-contained PyTorch EAT (Efficient Audio Transformer) backbone without timm/AutoModel bugs.

Matches HuggingFace `worstchan/EAT-base_epoch30_finetune_AS2M` & `worstchan/EAT-large_epoch20_finetune_AS2M`
state_dict keys 1:1 (`strict=True`), supports arbitrary short/long mel frames via positional-embedding
slicing/interpolation, and includes lightweight LoRA support for attention QKV/Proj layers.
"""
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_2tuple(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def _get_2d_sincos_pos_embed_flexible(embed_dim: int, grid_size: tuple[int, int]) -> np.ndarray:
    grid_h = np.arange(grid_size[0], dtype=np.float32)
    grid_w = np.arange(grid_size[1], dtype=np.float32)
    grid = np.stack(np.meshgrid(grid_w, grid_h), axis=0).reshape(2, 1, grid_size[0], grid_size[1])
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x.div(keep) * rand


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, act_layer=nn.GELU, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class PatchEmbed_new(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=1, embed_dim=768, stride=16):
        super().__init__()
        self.img_size = _to_2tuple(img_size)
        self.patch_size = _to_2tuple(patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=_to_2tuple(stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class FixedPositionalEncoder(nn.Module):
    def __init__(self, pos_embed: nn.Parameter):
        super().__init__()
        self.positions = pos_embed

    def forward(self, x: torch.Tensor, padding_mask=None) -> torch.Tensor:
        return self.positions


class AltAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False, qk_scale=None,
                 attn_drop: float = 0.0, proj_drop: float = 0.0, cosine_attention: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.cosine_attention = cosine_attention
        if cosine_attention:
            self.logit_scale = nn.Parameter(torch.log(10.0 * torch.ones((num_heads, 1, 1))))

    def forward(self, x: torch.Tensor, padding_mask=None, alibi_bias=None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if not self.cosine_attention and alibi_bias is None and padding_mask is None:
            drop_p = self.attn_drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
            return self.proj_drop(self.proj(out.transpose(1, 2).reshape(b, n, c)))
        dtype = q.dtype
        if self.cosine_attention:
            attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
            attn = attn * torch.clamp(self.logit_scale, max=float(np.log(100.0))).exp()
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1)
        if alibi_bias is not None:
            attn = attn.type_as(alibi_bias)
            attn[:, :alibi_bias.size(1)] += alibi_bias
        if padding_mask is not None and padding_mask.any():
            attn = attn.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf"))
        attn = self.attn_drop(attn.softmax(dim=-1, dtype=torch.float32).to(dtype=dtype))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(b, n, c)))


class AltBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = False,
                 qk_scale=None, drop: float = 0.0, attn_drop: float = 0.0, mlp_drop: float = 0.0,
                 post_mlp_drop: float = 0.0, drop_path: float = 0.0, act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, layer_norm_first: bool = True, ffn_targets: bool = False):
        super().__init__()
        self.layer_norm_first = layer_norm_first
        self.ffn_targets = ffn_targets
        self.norm1 = norm_layer(dim)
        self.attn = AltAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = _Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=mlp_drop)
        self.post_mlp_dropout = nn.Dropout(post_mlp_drop)

    def forward(self, x: torch.Tensor, padding_mask=None, alibi_bias=None):
        if self.layer_norm_first:
            x = x + self.drop_path(self.attn(self.norm1(x), padding_mask, alibi_bias))
            r = x = self.mlp(self.norm2(x))
            t = x
            x = r + self.drop_path(self.post_mlp_dropout(x))
            return x, (t if self.ffn_targets else x)
        x = x + self.drop_path(self.attn(x, padding_mask, alibi_bias))
        r = x = self.norm1(x)
        x = self.mlp(x)
        t = x
        x = self.norm2(r + self.drop_path(self.post_mlp_dropout(x)))
        return x, (t if self.ffn_targets else x)


class EAT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mode = config.model_variant
        self.local_encoder = PatchEmbed_new(
            img_size=config.img_size, patch_size=config.patch_size,
            in_chans=config.in_chans, embed_dim=config.embed_dim, stride=config.stride,
        )
        self.extra_tokens = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.pos_drop = nn.Dropout(p=config.drop_rate)
        nn.init.trunc_normal_(self.extra_tokens, std=0.02)
        self.fixed_positional_encoder = (
            FixedPositionalEncoder(self.build_sincos_pos_embed()) if config.fixed_positions else None
        )
        norm_layer = partial(nn.LayerNorm, eps=config.norm_eps, elementwise_affine=config.norm_affine)
        dpr = np.linspace(config.start_drop_path_rate, config.end_drop_path_rate, config.depth)
        self.blocks = nn.ModuleList([
            AltBlock(
                config.embed_dim, config.num_heads, config.mlp_ratio,
                qkv_bias=config.qkv_bias, drop=config.drop_rate, attn_drop=config.attn_drop_rate,
                mlp_drop=config.activation_dropout, post_mlp_drop=config.post_mlp_drop,
                drop_path=float(dpr[i]), norm_layer=norm_layer,
                layer_norm_first=config.layer_norm_first, ffn_targets=True,
            )
            for i in range(config.depth)
        ])
        self.pre_norm = norm_layer(config.embed_dim)
        if self.mode == "finetune":
            self.fc_norm = nn.LayerNorm(config.embed_dim)
            self.head = nn.Linear(config.embed_dim, config.num_classes, bias=True)
        else:
            self.head = nn.Identity()

    def build_sincos_pos_embed(self) -> nn.Parameter:
        w = self.config.mel_bins // self.config.patch_size
        pos = nn.Parameter(torch.zeros(1, self.config.max_length * w, self.config.embed_dim), requires_grad=False)
        emb = _get_2d_sincos_pos_embed_flexible(self.config.embed_dim, (self.config.max_length, w))
        pos.data.copy_(torch.from_numpy(emb).float().unsqueeze(0))
        return pos

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.local_encoder(x)
        if self.fixed_positional_encoder is not None:
            pos = self.fixed_positional_encoder(x, None)
            if x.size(1) <= pos.size(1):
                x = x + pos[:, :x.size(1), :].to(x.dtype)
            else:
                pos_t = F.interpolate(pos.transpose(1, 2), size=x.size(1), mode="linear", align_corners=False)
                x = x + pos_t.transpose(1, 2).to(x.dtype)
        x = torch.cat((self.extra_tokens.expand(b, -1, -1), x), dim=1)
        x = self.pre_norm(x)
        x = self.pos_drop(x)
        for blk in self.blocks:
            x, _ = blk(x)
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encode(x)
        if self.mode == "finetune":
            x = self.head(self.fc_norm(x[:, 0]))
        return x


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping an nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.randn(base.in_features, r, device=dev, dtype=dt) * (1.0 / np.sqrt(r)))
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.to(x.dtype) @ self.lora_b.to(x.dtype)) * self.scale


def apply_eat_lora(model: EAT, r: int = 16, alpha: float = 32.0, unfreeze_last_blocks: int = 2) -> list[nn.Parameter]:
    """Freeze EAT base, attach LoRA(qkv, proj) on all blocks, and unfreeze last N blocks + fc_norm."""
    model.requires_grad_(False)
    for blk in model.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, r=r, alpha=alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, r=r, alpha=alpha)
    if unfreeze_last_blocks > 0:
        for blk in model.blocks[-unfreeze_last_blocks:]:
            for p in blk.parameters():
                p.requires_grad_(True)
    if hasattr(model, "fc_norm"):
        model.fc_norm.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def load_eat_from_snapshot(snap_dir: Path, drop_classifier_head: bool = True) -> tuple[EAT, SimpleNamespace]:
    from safetensors.torch import load_file

    cfg_dict = json.loads((Path(snap_dir) / "config.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**cfg_dict)
    model = EAT(cfg)
    sd = {k.removeprefix("model."): v for k, v in load_file(str(Path(snap_dir) / "model.safetensors")).items()}
    if drop_classifier_head:
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        model.load_state_dict(sd, strict=False)
    else:
        model.load_state_dict(sd, strict=True)
    return model, cfg


class EatMelFrontend(nn.Module):
    """Batched GPU Kaldi-compatible 128-bin HTK log-mel frontend for EAT (16 kHz, 10 ms hop)."""

    def __init__(self, target_patch_mult: int = 16, norm_mean: float = -4.268, norm_std: float = 4.569):
        super().__init__()
        import torchaudio.compliance.kaldi as K

        mel_banks, _ = K.get_mel_banks(128, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
        mel_w = F.pad(mel_banks, (0, 1), mode="constant", value=0.0).T.contiguous()  # (257, 128)
        self.register_buffer("mel_w", mel_w.float())
        self.register_buffer("window", torch.hann_window(400, periodic=False))
        self.target_patch_mult = int(target_patch_mult)
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """wav_16k: (B, N) float32 -> (B, 1, T_pad, 128) float32."""
        x = wav_16k.float()
        x = x - x.mean(dim=-1, keepdim=True)
        frames = x.unfold(1, 400, 160)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        frames = torch.cat([frames[:, :, :1], frames[:, :, 1:] - 0.97 * frames[:, :, :-1]], dim=-1) * self.window
        spec = torch.fft.rfft(frames, n=512)
        pow_s = spec.real ** 2 + spec.imag ** 2
        mel = torch.log((pow_s @ self.mel_w).clamp(min=1.1920929e-7))
        mel = (mel - self.norm_mean) / (self.norm_std * 2.0)
        t = mel.shape[1]
        rem = t % self.target_patch_mult
        if rem != 0:
            mel = F.pad(mel, (0, 0, 0, self.target_patch_mult - rem))
        return mel.unsqueeze(1)


class AttentiveTokenPool(nn.Module):
    """Combines CLS token + attentive pooling over patch tokens."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(embed_dim, embed_dim // 4), nn.Tanh(), nn.Linear(embed_dim // 4, 1))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        cls_tok = tokens[:, 0]
        patches = tokens[:, 1:]
        w = torch.softmax(self.attn(patches), dim=1)
        pooled = (patches * w).sum(dim=1)
        return self.norm(0.5 * cls_tok + 0.5 * pooled)
