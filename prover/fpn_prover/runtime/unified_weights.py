# SPDX-License-Identifier: Apache-2.0
"""Per-layer serving-engine weights (HF layout, `torch`) for the ONE unified `PageStore -> trace` builder.

The unified trace builder (`pagestore_bridge.build_unified_trace_from_pagestore`) only computes the projections the
online capture does NOT carry: the attention producer (`q_raw / k_raw / v_raw`, `k_post`, MLA latents), `o_proj`,
the FFN slot intermediates `a(t, l, slot)` of the routed experts chosen by the engine (and the shared / dense slot when
the capture carries no `a`), `x_final` and the emitted-token logits.  Two interchangeable weight sources expose the
SAME `layer(li) -> dict` interface:

  * `VllmResidentWeights.from_vllm_worker(worker)` (online server, dense GQA families): ZERO-COPY views into the
    `bf16` parameters vLLM already holds resident on the GPU (fused `qkv_proj` / `gate_up_proj` split by row slicing)
    -> 0 duplicated weight matrices on the device;
  * `NativeCheckpointWeights(model_dir)` (prover daemon / benchmarks, EVERY family): exact native decode of the
    checkpoint shards (`bf16`, FP8 E4M3 x block `scale_inv`, MXFP4 E2M1 x UE8M0) to `bf16` on the device, streamed one
    layer at a time under a bounded device-memory LRU (`ResourceBudget`-sized), so a 30B MoE never needs a resident
    second copy.

For bf16 checkpoints both sources yield bit-identical tensors (hence bit-identical `trace_root`s); FP8 / MXFP4 decode is
a deterministic pure function of the native bytes.  Weight dict keys (HF row layout, `None` when absent):
  `wq, wk, wv, wo, bq, bk, bv, bo, q_norm, k_norm` (GQA) | `mla = {q | (q_a, q_b, q_a_ln), kv_a, kv_a_ln, kv_b}`,
  `in_norm, post_norm` (float64), `sg, su` (shared / dense gate & up) and for MoE layers
  `eg, eu` ((E, ff, d) bf16), `egb, eub` ((E, ff) or None), `act` (`FMC.ACT_*`).
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import full_model_commit as FMC


def _torch():
    import torch
    return torch


class _WeightsBase:
    device: str
    n_layers: int
    act_kind: int

    def layer(self, li: int) -> dict:
        raise NotImplementedError

    def lm_rows(self, tok_ids: list[int]):
        raise NotImplementedError

    final_norm = None


# =====================================================================================================================
# Native checkpoint decode (every family)
# =====================================================================================================================
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                 dtype=np.float32)


class NativeCheckpointWeights(_WeightsBase):
    """Exact native decode of a HF checkpoint directory to per-layer `bf16` device tensors (bounded LRU)."""

    def __init__(self, model_dir: str | Path, device: str = "cuda", *, max_cached_bytes: int | None = None,
                 expert_source=None):
        torch = _torch()
        self.dir = Path(model_dir)
        # `expert_source(li) -> (eg, eu)`: routed-expert gate / up decoded from weights a serving engine already holds
        # (`VllmResidentFp8Experts`); the layer cache then keeps only the non-expert tensors.
        self.expert_source = expert_source
        self.device = str(device)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.st = FMC.SafetensorsDir(self.dir)
        c = self.cfg
        self.n_layers = int(c["num_hidden_layers"])
        self.mt = str(c.get("model_type", ""))
        self.act_kind = FMC.ACT_GPTOSS if self.mt == "gpt_oss" else FMC.ACT_SWIGLU
        self.fp8_blk = tuple((c.get("quantization_config") or {}).get("weight_block_size") or (128, 128))
        if max_cached_bytes is None:
            from .budget import ResourceBudget
            max_cached_bytes = max(1 << 30, ResourceBudget().vram_limit_bytes // 8)
        self.max_cached_bytes = int(max_cached_bytes)
        self._cache: "OrderedDict[int, tuple[dict, int]]" = OrderedDict()
        self._cached_bytes = 0
        self._e2m1 = torch.tensor(_E2M1, dtype=torch.float32, device=self.device)
        fin = self._vec("model.norm.weight")
        self.final_norm = fin.to(torch.float64)
        self._lm_name = "lm_head.weight" if "lm_head.weight" in self.st else "model.embed_tokens.weight"

    # ------------------------------------------------------------------ raw decode helpers
    def _raw(self, name: str):
        torch = _torch()
        dt = self.st.dtype(name)
        shp = tuple(int(x) for x in self.st.shape(name))
        buf = bytearray(self.st.raw(name))
        tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
               "U8": torch.uint8, "F8_E4M3": torch.uint8, "I8": torch.int8}[dt]
        t = torch.frombuffer(buf, dtype=tdt) if len(buf) else torch.zeros(0, dtype=tdt)
        return t.reshape(shp).to(self.device), dt

    def _vec(self, name: str):
        t, _dt = self._raw(name)
        return t.float().reshape(-1)

    def _mat(self, name: str):
        """bf16 / f16 / f32 matrix, or FP8 E4M3 with `<name>_scale_inv` block scales -> bf16 (out, in)."""
        torch = _torch()
        t, dt = self._raw(name)
        if dt == "F8_E4M3":
            w = t.view(torch.float8_e4m3fn).float()
            s, _ = self._raw(name + "_scale_inv")
            bo, bi = self.fp8_blk
            s_full = s.float().repeat_interleave(bo, dim=0)[:w.shape[0]].repeat_interleave(bi, dim=1)[:, :w.shape[1]]
            return (w * s_full).to(torch.bfloat16)
        return t.to(torch.bfloat16)

    def _mxfp4(self, blk_name: str, scl_name: str):
        """gpt-oss MXFP4 `(E, R, nb, 16)` blocks (low nibble first) x UE8M0 `(E, R, nb)` -> `(E, R, nb * 32)` bf16."""
        torch = _torch()
        b, _ = self._raw(blk_name)
        s, _ = self._raw(scl_name)
        lo = (b & 0x0F).long()
        hi = (b >> 4).long()
        nib = torch.stack([lo, hi], dim=-1).reshape(*b.shape[:-1], 32)
        vals = self._e2m1[nib]
        sc = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.to(torch.int32) - 127)
        out = vals * sc[..., None]
        return out.reshape(*b.shape[:-2], b.shape[-2] * 32).to(torch.bfloat16)

    def _has(self, name: str) -> bool:
        return name in self.st

    # ------------------------------------------------------------------ public interface
    def _load_layer(self, li: int) -> dict:
        torch = _torch()
        p = f"model.layers.{li}"
        has = self._has
        L: dict = {"in_norm": self._vec(f"{p}.input_layernorm.weight").to(torch.float64),
                   "post_norm": self._vec(f"{p}.post_attention_layernorm.weight").to(torch.float64),
                   "act": self.act_kind}
        if has(f"{p}.self_attn.kv_a_proj_with_mqa.weight"):
            mla = {"kv_a": self._mat(f"{p}.self_attn.kv_a_proj_with_mqa.weight"),
                   "kv_a_ln": self._vec(f"{p}.self_attn.kv_a_layernorm.weight"),
                   "kv_b": self._mat(f"{p}.self_attn.kv_b_proj.weight")}
            if has(f"{p}.self_attn.q_a_proj.weight"):
                mla.update(q_a=self._mat(f"{p}.self_attn.q_a_proj.weight"),
                           q_a_ln=self._vec(f"{p}.self_attn.q_a_layernorm.weight"),
                           q_b=self._mat(f"{p}.self_attn.q_b_proj.weight"))
            else:
                mla["q"] = self._mat(f"{p}.self_attn.q_proj.weight")
            L["mla"] = mla
            L["wo"] = self._mat(f"{p}.self_attn.o_proj.weight")
        else:
            for k, nm in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj")):
                L[k] = self._mat(f"{p}.self_attn.{nm}.weight")
            for k, nm in (("q_norm", "q_norm"), ("k_norm", "k_norm")):
                L[k] = self._vec(f"{p}.self_attn.{nm}.weight") if has(f"{p}.self_attn.{nm}.weight") else None
        for k, nm in (("bq", "q_proj"), ("bk", "k_proj"), ("bv", "v_proj"), ("bo", "o_proj")):
            L[k] = self._raw(f"{p}.self_attn.{nm}.bias")[0].to(torch.bfloat16) if has(f"{p}.self_attn.{nm}.bias") else None
        # ---- FFN
        rname = f"{p}.mlp.gate.weight" if has(f"{p}.mlp.gate.weight") else f"{p}.mlp.router.weight"
        L["sg"] = L["su"] = None
        if has(rname):
            if has(f"{p}.mlp.experts.gate_up_proj_blocks"):
                GU = self._mxfp4(f"{p}.mlp.experts.gate_up_proj_blocks", f"{p}.mlp.experts.gate_up_proj_scales")
                gub = self._raw(f"{p}.mlp.experts.gate_up_proj_bias")[0].to(torch.bfloat16)
                L.update(eg=GU[:, 0::2].contiguous(), eu=GU[:, 1::2].contiguous(),
                         egb=gub[:, 0::2].contiguous(), eub=gub[:, 1::2].contiguous())
            elif self.expert_source is not None:
                L["eg"] = L["eu"] = None                      # attached per call by `layer()` (never cached)
                L["egb"] = L["eub"] = None
            else:
                L["eg"], L["eu"] = self.native_experts(li)
                L["egb"] = L["eub"] = None
            for sp in ("shared_experts", "shared_expert"):
                if has(f"{p}.mlp.{sp}.gate_proj.weight"):
                    L["sg"] = self._mat(f"{p}.mlp.{sp}.gate_proj.weight")
                    L["su"] = self._mat(f"{p}.mlp.{sp}.up_proj.weight")
        else:
            L["sg"] = self._mat(f"{p}.mlp.gate_proj.weight")
            L["su"] = self._mat(f"{p}.mlp.up_proj.weight")
        return L

    def native_experts(self, li: int):
        """Routed-expert gate / up of layer `li` decoded from the checkpoint shards (per-expert tensors)."""
        torch = _torch()
        p = f"model.layers.{li}"
        rname = f"{p}.mlp.gate.weight"
        E = int(self.st.shape(rname)[0])
        return (torch.stack([self._mat(f"{p}.mlp.experts.{e}.gate_proj.weight") for e in range(E)]),
                torch.stack([self._mat(f"{p}.mlp.experts.{e}.up_proj.weight") for e in range(E)]))

    def layer(self, li: int) -> dict:
        L = self._layer_cached(li)
        if self.expert_source is not None and "eg" in L and L["eg"] is None:
            eg, eu = self.expert_source(li)
            return {**L, "eg": eg, "eu": eu}
        return L

    def _layer_cached(self, li: int) -> dict:
        hit = self._cache.get(li)
        if hit is not None:
            self._cache.move_to_end(li)
            return hit[0]
        L = self._load_layer(li)
        nb = sum(int(v.numel() * v.element_size()) for v in _iter_tensors(L))
        # Sweep-friendly bounded cache: every pass walks layers 0..L-1 in order, under which LRU eviction misses on
        # EVERY layer once the model exceeds the budget.  Keep what is cached and stream the overflow layers instead
        # (steady state: the first layers that fit always hit, only the rest are re-decoded each pass).
        if self._cached_bytes + nb <= self.max_cached_bytes:
            self._cache[li] = (L, nb)
            self._cached_bytes += nb
        return L

    def lm_rows(self, tok_ids: list[int]):
        """Emitted-token `lm_head` (or tied `embed_tokens`) rows, read row-by-row from the shard (no full-matrix load)."""
        torch = _torch()
        m = self.st._hdr[self._lm_name]
        esz = {"BF16": 2, "F16": 2, "F32": 4}[m["dtype"]]
        tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[m["dtype"]]
        row_b = int(m["shape"][1]) * esz
        rows = []
        with open(m["file"], "rb") as fh:
            for t in tok_ids:
                fh.seek(m["off"] + int(t) * row_b)
                rows.append(torch.frombuffer(bytearray(fh.read(row_b)), dtype=tdt))
        return torch.stack(rows).to(self.device).to(torch.bfloat16)

    def release(self) -> None:
        self._cache.clear()
        self._cached_bytes = 0


def _iter_tensors(d):
    for v in d.values():
        if isinstance(v, dict):
            yield from _iter_tensors(v)
        elif hasattr(v, "element_size"):
            yield v


# =====================================================================================================================
# vLLM-resident zero-copy weights (online server, dense GQA families)
# =====================================================================================================================
class VllmResidentWeights(_WeightsBase):
    """ZERO-COPY per-layer views into the `bf16` parameters a vLLM worker already holds on the GPU (dense GQA; TP=1)."""

    def __init__(self, layers: list[dict], final_norm, lm_full, vocab: int, device: str):
        self._layers = layers
        self.final_norm = final_norm
        self._lm = lm_full
        self.vocab = int(vocab)
        self.device = device
        self.n_layers = len(layers)
        self.act_kind = FMC.ACT_SWIGLU

    @staticmethod
    def _resolve_vllm_model(worker):
        cand = worker
        for path in (("model_runner", "model"), ("worker", "model_runner", "model"), ("driver_worker", "model_runner", "model")):
            obj = worker
            try:
                for a in path:
                    obj = getattr(obj, a)
                cand = obj
                break
            except AttributeError:
                continue
        else:
            get_model = getattr(worker, "get_model", None)
            if callable(get_model):
                cand = get_model()
        for attr in ("module", "_orig_mod"):
            inner = getattr(cand, attr, None)
            if inner is not None and hasattr(inner, "model"):
                cand = inner
        if not hasattr(cand, "model") or not hasattr(cand.model, "layers"):
            raise TypeError(f"cannot locate `model.layers` on vLLM worker object {type(worker).__name__}")
        return cand

    @classmethod
    def from_vllm_worker(cls, worker) -> "VllmResidentWeights":
        torch = _torch()
        model = cls._resolve_vllm_model(worker)
        cfg = None
        for path in (("model_config", "hf_config"), ("vllm_config", "model_config", "hf_config")):
            obj = worker
            try:
                for a in path:
                    obj = getattr(obj, a)
                cfg = obj
                break
            except AttributeError:
                continue
        if cfg is None:
            cfg = getattr(model, "config")
        cget = (lambda k, d=None: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
        n_q = int(cget("num_attention_heads"))
        n_kv = int(cget("num_key_value_heads") or n_q)
        d_model = int(cget("hidden_size"))
        hd = int(cget("head_dim") or d_model // n_q)
        d_ff = int(cget("intermediate_size"))
        vocab = int(cget("vocab_size"))
        tie = bool(cget("tie_word_embeddings", False))
        d_q, d_kv = n_q * hd, n_kv * hd

        def _m(t):
            t = t.detach()
            if t.dtype != torch.bfloat16:
                raise TypeError(f"VllmResidentWeights expects resident bf16 weights, got {t.dtype}")
            return t

        layers, dev = [], None
        for li, layer in enumerate(model.model.layers):
            at, mlp = layer.self_attn, layer.mlp
            if not hasattr(mlp, "gate_up_proj"):
                raise TypeError(f"layer {li}: VllmResidentWeights supports dense GQA MLP layers only")
            w_qkv = _m(at.qkv_proj.weight)
            if w_qkv.shape[0] != d_q + 2 * d_kv:
                raise ValueError(f"layer {li}: qkv_proj rows {w_qkv.shape[0]} != {d_q + 2 * d_kv} (tensor parallel > 1?)")
            w_gu = _m(mlp.gate_up_proj.weight)
            if w_gu.shape[0] != 2 * d_ff:
                raise ValueError(f"layer {li}: gate_up_proj rows {w_gu.shape[0]} != {2 * d_ff}")
            dev = w_qkv.device
            L = {"in_norm": layer.input_layernorm.weight.detach().to(torch.float64),
                 "post_norm": layer.post_attention_layernorm.weight.detach().to(torch.float64),
                 "wq": w_qkv[:d_q], "wk": w_qkv[d_q:d_q + d_kv], "wv": w_qkv[d_q + d_kv:], "wo": _m(at.o_proj.weight),
                 "sg": w_gu[:d_ff], "su": w_gu[d_ff:], "act": FMC.ACT_SWIGLU, "bo": None}
            b_qkv = getattr(at.qkv_proj, "bias", None)
            if b_qkv is not None:
                b_qkv = b_qkv.detach()
                L["bq"], L["bk"], L["bv"] = b_qkv[:d_q], b_qkv[d_q:d_q + d_kv], b_qkv[d_q + d_kv:]
            else:
                L["bq"] = L["bk"] = L["bv"] = None
            qn = getattr(at, "q_norm", None)
            L["q_norm"] = qn.weight.detach().float() if qn is not None else None
            L["k_norm"] = at.k_norm.weight.detach().float() if qn is not None else None
            layers.append(L)
        lm_mod = getattr(model, "lm_head", None)
        lm_full = model.model.embed_tokens.weight if (tie or lm_mod is None or getattr(lm_mod, "weight", None) is None) \
            else lm_mod.weight
        return cls(layers, model.model.norm.weight.detach().to(torch.float64), _m(lm_full), vocab, str(dev))

    def layer(self, li: int) -> dict:
        return self._layers[li]

    def lm_rows(self, tok_ids: list[int]):
        torch = _torch()
        return self._lm.index_select(0, torch.tensor([int(t) for t in tok_ids], device=self._lm.device, dtype=torch.long))

    def weight_storage_ptrs(self) -> set[int]:
        ptrs = {int(self._lm.data_ptr())}
        for L in self._layers:
            for k in ("wq", "wk", "wv", "wo", "sg", "su"):
                ptrs.add(int(L[k].data_ptr()))
        return ptrs


class VllmResidentFp8Experts:
    """Routed-expert gate / up of a block-FP8 MoE (Qwen3-MoE-FP8) decoded on the GPU from the FP8 `w13_weight` +
    `w13_weight_scale_inv` a vLLM worker already holds (TP = EP = 1): zero shard reads and zero duplicate residency
    for the online `C_pre` builder.  The decode is the exact op sequence of `NativeCheckpointWeights._mat`
    (`fp8 -> f32`, `x` block scale in f32, `-> bf16`), and `verify_against(native, layers)` checks bit equality with
    the checkpoint decode before use (vLLM backends that re-layout FP8 MoE weights fail it and must not be used)."""

    def __init__(self, worker, block=(128, 128), expert_chunk: int = 32):
        model = VllmResidentWeights._resolve_vllm_model(worker)
        self._mods = []
        for li, layer in enumerate(model.model.layers):
            ex = getattr(getattr(layer, "mlp", None), "experts", None)
            ex = getattr(ex, "routed_experts", ex)          # vLLM 0.33: MoERunner -> routed_experts (FusedMoE)
            w = getattr(ex, "w13_weight", None)
            sc = getattr(ex, "w13_weight_scale_inv", None)
            if w is None or sc is None:
                raise TypeError(f"layer {li}: no block-FP8 w13_weight / w13_weight_scale_inv on the vLLM MoE module")
            self._mods.append((w, sc))
        self.block = tuple(int(b) for b in block)
        self.chunk = int(expert_chunk)

    def __call__(self, li: int):
        torch = _torch()
        w13, sc = self._mods[li]
        E, two_i, H = (int(x) for x in w13.shape)
        bo, bi = self.block
        out = torch.empty((E, two_i, H), dtype=torch.bfloat16, device=w13.device)
        for e0 in range(0, E, self.chunk):
            w = w13[e0:e0 + self.chunk]
            w = (w.view(torch.float8_e4m3fn) if w.dtype == torch.uint8 else w).float()
            s = sc[e0:e0 + self.chunk].float()
            s_full = s.repeat_interleave(bo, dim=1)[:, :two_i].repeat_interleave(bi, dim=2)[:, :, :H]
            out[e0:e0 + self.chunk] = (w * s_full).to(torch.bfloat16)
        i = two_i // 2
        return out[:, :i], out[:, i:]

    def verify_against(self, native: "NativeCheckpointWeights", layers=(0,)) -> None:
        torch = _torch()
        for li in layers:
            eg, eu = self(li)
            ng, nu = native.native_experts(li)
            if not (torch.equal(eg, ng) and torch.equal(eu, nu)):
                raise ValueError(f"layer {li}: vLLM-resident FP8 expert decode != checkpoint decode (re-laid-out "
                                 "kernel format?) -- refusing to build trace roots from it")


def gelu_or_act(g, u, act_kind: int):
    """Serving-engine FFN activation on float tensors: SwiGLU or gpt-oss clamped GLU."""
    torch = _torch()
    if int(act_kind) == FMC.ACT_GPTOSS:
        gc = torch.clamp(g, max=7.0)
        uc = torch.clamp(u, -7.0, 7.0)
        return (uc + 1.0) * gc * torch.sigmoid(1.702 * gc)
    return torch.nn.functional.silu(g) * u


__all__ = ["NativeCheckpointWeights", "VllmResidentWeights", "VllmResidentFp8Experts", "gelu_or_act", "math"]
