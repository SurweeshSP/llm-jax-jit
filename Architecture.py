import math
from dataclasses import dataclass

@dataclass
class LLMConfig:
    vocab_size:   int = 8_000
    d_model:      int = 256
    n_heads:      int = 8
    n_layers:     int = 6
    d_ff:         int = 1_024
    max_seq_len:  int = 512
    dropout:      float = 0.1
    tie_weights:  bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def count_parameters(named_params) -> int:
    return sum(p.size for p in named_params)


import numpy as np

class NumpyLLM:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._init_weights()

    def _init_weights(self):
        cfg = self.cfg
        rng = np.random.default_rng(42)

        def normal(shape, std=0.02):
            return rng.normal(0, std, shape).astype(np.float32)

        self.token_emb = normal((cfg.vocab_size, cfg.d_model))
        self.pos_emb   = normal((cfg.max_seq_len, cfg.d_model))

        self.layers = []
        for _ in range(cfg.n_layers):
            layer = dict(
                # attention
                W_qkv   = normal((cfg.d_model, 3 * cfg.d_model)),
                b_qkv   = np.zeros(3 * cfg.d_model, dtype=np.float32),
                W_o     = normal((cfg.d_model, cfg.d_model)),
                b_o     = np.zeros(cfg.d_model, dtype=np.float32),
                # FFN
                W1      = normal((cfg.d_model, cfg.d_ff)),
                b1      = np.zeros(cfg.d_ff, dtype=np.float32),
                W2      = normal((cfg.d_ff, cfg.d_model)),
                b2      = np.zeros(cfg.d_model, dtype=np.float32),
                # LayerNorm (pre-norm)
                ln1_g   = np.ones(cfg.d_model, dtype=np.float32),
                ln1_b   = np.zeros(cfg.d_model, dtype=np.float32),
                ln2_g   = np.ones(cfg.d_model, dtype=np.float32),
                ln2_b   = np.zeros(cfg.d_model, dtype=np.float32),
            )
            self.layers.append(layer)

        self.ln_f_g = np.ones(cfg.d_model, dtype=np.float32)
        self.ln_f_b = np.zeros(cfg.d_model, dtype=np.float32)
        # LM head — weight-tied to token_emb (shape: vocab × d_model)

    @staticmethod
    def layer_norm(x, g, b, eps=1e-5):
        mean = x.mean(-1, keepdims=True)
        std  = x.std(-1, keepdims=True) + eps
        return g * (x - mean) / std + b

    @staticmethod
    def gelu(x):
        return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

    def attention(self, x, layer):
        cfg = self.cfg
        T   = x.shape[0]
        H   = cfg.n_heads
        Dh  = cfg.head_dim

        qkv = x @ layer["W_qkv"] + layer["b_qkv"]
        q, k, v = np.split(qkv, 3, axis=-1)

        # reshape to H × T × Dh
        q = q.reshape(T, H, Dh).transpose(1, 0, 2)
        k = k.reshape(T, H, Dh).transpose(1, 0, 2)
        v = v.reshape(T, H, Dh).transpose(1, 0, 2)

        # scaled dot-product attention
        scale  = math.sqrt(Dh)
        scores = np.matmul(q, k.transpose(0, 2, 1)) / scale # H × T × T

        # causal mask
        mask   = np.triu(np.full((T, T), -1e9), k=1)
        scores = scores + mask

        attn   = np.exp(scores - scores.max(-1, keepdims=True))
        attn   = attn / (attn.sum(-1, keepdims=True) + 1e-9)

        out    = np.matmul(attn, v)                          # H × T × Dh
        out    = out.transpose(1, 0, 2).reshape(T, cfg.d_model)
        return out @ layer["W_o"] + layer["b_o"]


    def ffn(self, x, layer):
        return self.gelu(x @ layer["W1"] + layer["b1"]) @ layer["W2"] + layer["b2"]


    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        T = len(token_ids)
        x = self.token_emb[token_ids] + self.pos_emb[:T]

        for layer in self.layers:
            x = x + self.attention(self.layer_norm(x, layer["ln1_g"], layer["ln1_b"]), layer)
            x = x + self.ffn(self.layer_norm(x, layer["ln2_g"], layer["ln2_b"]), layer)

        x      = self.layer_norm(x, self.ln_f_g, self.ln_f_b)
        logits = x @ self.token_emb.T
        return logits

    def param_count(self) -> int:
        total  = self.token_emb.size + self.pos_emb.size
        total += self.ln_f_g.size + self.ln_f_b.size
        for layer in self.layers:
            total += sum(v.size for v in layer.values())
        return total

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


if _TORCH_AVAILABLE:

    class MultiHeadAttention(nn.Module):
        def __init__(self, cfg: LLMConfig):
            super().__init__()
            self.cfg   = cfg
            self.qkv   = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
            self.out   = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
            self.drop  = nn.Dropout(cfg.dropout)
            self.scale = math.sqrt(cfg.head_dim)

        def forward(self, x, mask=None):
            B, T, D = x.shape
            H, Dh   = self.cfg.n_heads, self.cfg.head_dim

            qkv = self.qkv(x).reshape(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

            if mask is None:
                mask = torch.triu(
                    torch.full((T, T), float("-inf"), device=x.device), diagonal=1
                )
            scores = scores + mask

            attn = F.softmax(scores, dim=-1)
            attn = self.drop(attn)

            out  = torch.matmul(attn, v)                # B×H×T×Dh
            out  = out.transpose(1, 2).reshape(B, T, D)
            return self.out(out)


    class FFN(nn.Module):
        def __init__(self, cfg: LLMConfig):
            super().__init__()
            self.w1   = nn.Linear(cfg.d_model, cfg.d_ff)
            self.w2   = nn.Linear(cfg.d_ff,   cfg.d_model)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x):
            return self.w2(self.drop(F.gelu(self.w1(x))))


    class TransformerBlock(nn.Module):
        def __init__(self, cfg: LLMConfig):
            super().__init__()
            self.ln1  = nn.LayerNorm(cfg.d_model)
            self.attn = MultiHeadAttention(cfg)
            self.ln2  = nn.LayerNorm(cfg.d_model)
            self.ffn  = FFN(cfg)

        def forward(self, x, mask=None):
            x = x + self.attn(self.ln1(x), mask)
            x = x + self.ffn(self.ln2(x))
            return x


    class TorchLLM(nn.Module):

        def __init__(self, cfg: LLMConfig):
            super().__init__()
            self.cfg       = cfg
            self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb   = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.drop      = nn.Dropout(cfg.dropout)
            self.blocks    = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
            self.ln_f      = nn.LayerNorm(cfg.d_model)
            self.lm_head   = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            if cfg.tie_weights:
                self.lm_head.weight = self.token_emb.weight   # weight tying

            self._init_weights()

        def _init_weights(self):
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if isinstance(module, nn.Linear) and module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

        def forward(self, token_ids: "torch.Tensor") -> "torch.Tensor":
            B, T = token_ids.shape
            assert T <= self.cfg.max_seq_len, "Sequence too long"

            positions = torch.arange(T, device=token_ids.device).unsqueeze(0)
            x = self.drop(self.token_emb(token_ids) + self.pos_emb(positions))

            causal_mask = torch.triu(
                torch.full((T, T), float("-inf"), device=token_ids.device), diagonal=1
            )
            for block in self.blocks:
                x = block(x, causal_mask)

            x = self.ln_f(x)
            return self.lm_head(x)

        def param_count(self, trainable_only=True) -> int:
            if trainable_only:
                return sum(p.numel() for p in self.parameters() if p.requires_grad)
            return sum(p.numel() for p in self.parameters())

        def to_fp16(self) -> "TorchLLM":
            return self.half()

        def quantize_int8(self) -> nn.Module:
            quantized = torch.quantization.quantize_dynamic(
                self.cpu(),
                {nn.Linear},
                dtype=torch.qint8
            )
            return quantized

        def model_size_mb(self) -> float:
            param_size  = sum(p.nelement() * p.element_size() for p in self.parameters())
            buffer_size = sum(b.nelement() * b.element_size() for b in self.buffers())
            return (param_size + buffer_size) / (1024 ** 2)

        @torch.no_grad()
        def generate(self, prompt_ids: "torch.Tensor", max_new_tokens: int = 50,
                     temperature: float = 1.0, top_k: int = 50) -> "torch.Tensor":
            self.eval()
            for _ in range(max_new_tokens):
                ids_cond = prompt_ids[:, -self.cfg.max_seq_len:]
                logits   = self(ids_cond)[:, -1, :]       # (1, vocab)

                if temperature != 1.0:
                    logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")

                probs    = F.softmax(logits, dim=-1)
                next_id  = torch.multinomial(probs, num_samples=1)
                prompt_ids = torch.cat([prompt_ids, next_id], dim=1)

            return prompt_ids

try:
    import jax
    import jax.numpy as jnp
    from jax import random, jit, vmap
    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False


if _JAX_AVAILABLE:

    def jax_init_params(cfg: LLMConfig, key) -> dict:
        def split(k, n=2):
            return random.split(k, n)

        def W(key, shape, std=0.02):
            return random.normal(key, shape, dtype=jnp.float32) * std

        params = {}

        key, k1, k2 = random.split(key, 3)
        params["token_emb"] = W(k1, (cfg.vocab_size, cfg.d_model))
        params["pos_emb"]   = W(k2, (cfg.max_seq_len, cfg.d_model))

        params["layers"] = []
        for _ in range(cfg.n_layers):
            key, *ks = random.split(key, 7)
            layer = dict(
                W_qkv = W(ks[0], (cfg.d_model, 3 * cfg.d_model)),
                b_qkv = jnp.zeros(3 * cfg.d_model),
                W_o   = W(ks[1], (cfg.d_model, cfg.d_model)),
                b_o   = jnp.zeros(cfg.d_model),
                W1    = W(ks[2], (cfg.d_model, cfg.d_ff)),
                b1    = jnp.zeros(cfg.d_ff),
                W2    = W(ks[3], (cfg.d_ff, cfg.d_model)),
                b2    = jnp.zeros(cfg.d_model),
                ln1_g = jnp.ones(cfg.d_model),
                ln1_b = jnp.zeros(cfg.d_model),
                ln2_g = jnp.ones(cfg.d_model),
                ln2_b = jnp.zeros(cfg.d_model),
            )
            params["layers"].append(layer)

        params["ln_f_g"] = jnp.ones(cfg.d_model)
        params["ln_f_b"] = jnp.zeros(cfg.d_model)
        return params


    def jax_layer_norm(x, g, b, eps=1e-5):
        mean = x.mean(-1, keepdims=True)
        std  = jnp.sqrt(x.var(-1, keepdims=True) + eps)
        return g * (x - mean) / std + b


    def jax_gelu(x):
        return 0.5 * x * (1 + jnp.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


    def jax_attention(x, layer, cfg: LLMConfig):
        T   = x.shape[0]
        H   = cfg.n_heads
        Dh  = cfg.head_dim

        qkv    = x @ layer["W_qkv"] + layer["b_qkv"]
        q, k, v = jnp.split(qkv, 3, axis=-1)

        q = q.reshape(T, H, Dh).transpose(1, 0, 2)
        k = k.reshape(T, H, Dh).transpose(1, 0, 2)
        v = v.reshape(T, H, Dh).transpose(1, 0, 2)

        scale  = math.sqrt(Dh)
        scores = jnp.matmul(q, k.transpose(0, 2, 1)) / scale

        # causal mask
        mask   = jnp.triu(jnp.full((T, T), -1e9), k=1)
        scores = scores + mask

        attn   = jax.nn.softmax(scores, axis=-1)
        out    = jnp.matmul(attn, v).transpose(1, 0, 2).reshape(T, cfg.d_model)
        return out @ layer["W_o"] + layer["b_o"]


    def jax_ffn(x, layer):
        return jax_gelu(x @ layer["W1"] + layer["b1"]) @ layer["W2"] + layer["b2"]


    def jax_forward(params: dict, token_ids, cfg: LLMConfig):
        T = token_ids.shape[0]
        x = params["token_emb"][token_ids] + params["pos_emb"][:T]

        for layer in params["layers"]:
            x = x + jax_attention(
                jax_layer_norm(x, layer["ln1_g"], layer["ln1_b"]), layer, cfg
            )
            x = x + jax_ffn(
                jax_layer_norm(x, layer["ln2_g"], layer["ln2_b"]), layer
            )

        x      = jax_layer_norm(x, params["ln_f_g"], params["ln_f_b"])
        logits = x @ params["token_emb"].T       # weight-tied LM head
        return logits


    def make_jit_forward(cfg: LLMConfig):
        return jit(lambda params, ids: jax_forward(params, ids, cfg))



class QuantizationUtils:

    @staticmethod
    def quantize_affine(weight: np.ndarray, bits: int = 8):
        qmax   = 2 ** bits - 1
        w_min, w_max = weight.min(), weight.max()
        scale  = (w_max - w_min) / qmax if w_max != w_min else 1.0
        zero   = int(round(-w_min / scale))
        q      = np.clip(np.round(weight / scale) + zero, 0, qmax).astype(np.uint8)
        return q, scale, zero

    @staticmethod
    def dequantize_affine(q: np.ndarray, scale: float, zero: int) -> np.ndarray:
        return (q.astype(np.float32) - zero) * scale

    @staticmethod
    def quantize_symmetric(weight: np.ndarray, bits: int = 8):
        qmax  = 2 ** (bits - 1) - 1
        scale = np.abs(weight).max() / qmax if weight.max() != 0 else 1.0
        q     = np.clip(np.round(weight / scale), -qmax, qmax).astype(np.int8)
        return q, scale

    @staticmethod
    def dequantize_symmetric(q: np.ndarray, scale: float) -> np.ndarray:
        return q.astype(np.float32) * scale

    @staticmethod
    def quantize_fp16(weight: np.ndarray) -> np.ndarray:
        return weight.astype(np.float16)

    @staticmethod
    def quantize_model_numpy(model: "NumpyLLM", method: str = "symmetric") -> dict:
        quantized = {}
        fn = (QuantizationUtils.quantize_symmetric
            if method == "symmetric"
            else QuantizationUtils.quantize_affine)

        def _quant(name, arr):
            if method == "symmetric":
                q, s = fn(arr)
                quantized[name] = {"q": q, "scale": s, "method": "symmetric"}
            else:
                q, s, z = fn(arr)
                quantized[name] = {"q": q, "scale": s, "zero": z, "method": "affine"}

        _quant("token_emb", model.token_emb)
        _quant("pos_emb",   model.pos_emb)
        for i, layer in enumerate(model.layers):
            for key, val in layer.items():
                if val.ndim >= 2:
                    _quant(f"layer{i}/{key}", val)

        return quantized

    @staticmethod
    def size_report(model: "NumpyLLM", quantized: dict) -> str:
        fp32_bytes = model.token_emb.nbytes + model.pos_emb.nbytes
        for layer in model.layers:
            fp32_bytes += sum(v.nbytes for v in layer.values())

        int8_bytes = sum(
            info["q"].nbytes + 8
            for info in quantized.values()
        )
        return (
            f"FP32 model size : {fp32_bytes / 1024**2:.2f} MB\n"
            f"INT8 model size : {int8_bytes / 1024**2:.2f} MB\n"
            f"Compression     : {fp32_bytes / int8_bytes:.1f}×"
        )

def run_demo():
    cfg = LLMConfig()

    print(sep)
    print("  Compact LLM — Parameter & Quantization Demo")
    print(sep)

    print("\n   NumPy backend")
    np_model = NumpyLLM(cfg)
    n_params  = np_model.param_count()
    print(f"    Parameters : {n_params:,}  ({n_params/1e6:.2f} M)")

    token_ids = np.array([1, 42, 300, 7, 512], dtype=np.int32)
    logits    = np_model.forward(token_ids)
    print(f"    Input  shape : {token_ids.shape}")
    print(f"    Output shape : {logits.shape}")
    print(f"    Sample logits[:3, :5] =\n{logits[:3, :5]}")

    print("\n   INT8 Quantization (NumPy weights)")
    quantized = QuantizationUtils.quantize_model_numpy(np_model, method="symmetric")
    report    = QuantizationUtils.size_report(np_model, quantized)
    print("   ", report.replace("\n", "\n    "))

    info  = quantized["token_emb"]
    recon = QuantizationUtils.dequantize_symmetric(info["q"], info["scale"])
    mse   = np.mean((np_model.token_emb - recon) ** 2)
    print(f"    Token-emb roundtrip MSE : {mse:.6f}")

    if _TORCH_AVAILABLE:
        print("\n   PyTorch backend")
        torch_model = TorchLLM(cfg)
        n_pt        = torch_model.param_count()
        print(f"    Trainable parameters : {n_pt:,}  ({n_pt/1e6:.2f} M)")
        print(f"    FP32 model size      : {torch_model.model_size_mb():.2f} MB")

        ids    = torch.randint(0, cfg.vocab_size, (1, 16))
        out    = torch_model(ids)
        print(f"    Input  shape : {tuple(ids.shape)}")
        print(f"    Output shape : {tuple(out.shape)}")

        # FP16
        fp16_model = TorchLLM(cfg).to_fp16()
        fp16_mb    = fp16_model.model_size_mb()
        print(f"    FP16 model size      : {fp16_mb:.2f} MB")

        # Dynamic INT8
        int8_model = torch_model.quantize_int8()
        int8_bytes = sum(
            p.nelement() * p.element_size() for p in int8_model.parameters()
        )
        print(f"    INT8 model size (approx) : {int8_bytes / 1024**2:.2f} MB")

        # Generation
        prompt = torch.tensor([[1, 42, 300]], dtype=torch.long)
        gen    = torch_model.generate(prompt, max_new_tokens=5, temperature=0.8)
        print(f"    Generation demo — input {list(prompt[0].numpy())} "
            f"→ output {list(gen[0].numpy())}")

    else:
        print("\n   PyTorch not installed — skipping")

    if _JAX_AVAILABLE:
        print("\n   JAX backend")
        key    = random.PRNGKey(0)
        params = jax_init_params(cfg, key)

        total_jax = sum(
            v.size for v in jax.tree_util.tree_leaves(params)
        )
        print(f"    Parameters : {total_jax:,}  ({total_jax/1e6:.2f} M)")

        jit_fwd = make_jit_forward(cfg)
        ids_jax = jnp.array([1, 42, 300, 7, 512])

        logits_jax = jit_fwd(params, ids_jax)
        print(f"    Input  shape : {ids_jax.shape}")
        print(f"    Output shape : {logits_jax.shape}")
        print(f"    Sample logits[:3, :5] =\n{np.array(logits_jax[:3, :5])}")

    else:
        print("\n   JAX not installed — skipping")

    print(f"\n{sep}")
    print(sep)


if __name__ == "__main__":
    run_demo()
