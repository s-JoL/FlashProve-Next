# SPDX-License-Identifier: Apache-2.0
"""Synthetic but REAL native-format checkpoints for the ONE unified `LLM_INFERENCE_V2` circuit (tests & audits).

Every family is written byte-for-byte in its native on-disk format (sharded `safetensors` + `config.json`) and is
committed by the production path `MoEModelCommitment.build_from_safetensors` -- there is no test-only commitment
format.  Families:

  * dense GQA:  `qwen3` (QK-Norm), `llama3` (no QK-Norm, Llama-3 piecewise RoPE scaling), `qwen2` (q/k/v bias),
                `mistral` (no QK-Norm, plain RoPE);
  * MoE:        `qwen3moe_fp8` (FP8 E4M3 + block scales, E = 128, top-8, softmax renorm), `gptoss_mxfp4` (MXFP4,
                E = 32, top-4, router / expert biases, q/k/v/o bias, sinks, YaRN), `glm_sigmoid_shared` (MLA with
                q-LoRA, sigmoid + correction bias, shared expert), `deepseek_v2_softmax` (MLA, softmax over all experts,
                2 shared experts, layer-0 dense).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import full_model_commit as FMC

DENSE_FAMILIES = ("dense", "llama3", "qwen2", "mistral")
MOE_FAMILIES = ("qwen3moe_fp8", "gptoss_mxfp4", "glm_sigmoid_shared", "deepseek_v2_softmax")

# exact gpt-oss-20b `rope_scaling` (`/opt/fpn-models/gpt-oss-20b/config.json`)
GPTOSS_YARN = {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 32.0, "original_max_position_embeddings": 4096,
               "rope_type": "yarn", "truncate": False}
# exact Llama-3.1-8B-Instruct `rope_scaling`
LLAMA31_ROPE = {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192, "rope_type": "llama3"}


@dataclass(frozen=True)
class SynthGeom:
    d_model: int = 32
    vocab: int = 24
    n_layers: int = 2
    n_q: int = 2
    n_kv: int = 1
    head_dim: int = 16
    d_ff: int = 96
    eos_id: int = 3


def bf16(a) -> tuple[str, np.ndarray]:
    return ("BF16", FMC.encode_bf16(np.asarray(a, dtype=np.float64)))


def fp8_block(a, blk) -> tuple[tuple[str, np.ndarray], tuple[str, np.ndarray]]:
    a = np.asarray(a, dtype=np.float64)
    bo, bi = blk
    R, C = a.shape
    sc = np.zeros((-(-R // bo), -(-C // bi)), dtype=np.float32)
    q = np.zeros_like(a)
    for i in range(sc.shape[0]):
        for j in range(sc.shape[1]):
            blkv = a[i * bo:(i + 1) * bo, j * bi:(j + 1) * bi]
            sc[i, j] = np.float32(max(float(np.max(np.abs(blkv))) / 448.0, 1e-8))
            q[i * bo:(i + 1) * bo, j * bi:(j + 1) * bi] = blkv / float(sc[i, j])
    return ("F8_E4M3", FMC.encode_fp8_e4m3(q)), ("F32", sc)


def _attn(rng, t, p, G: SynthGeom, fp8=None, bias=False, o_bias=False, sinks=False, qk_norm=True, mla=False):
    D, NQ, NKV, HD = G.d_model, G.n_q, G.n_kv, G.head_dim

    def put(name, a):
        if fp8 is not None:
            w, s = fp8_block(a, fp8)
            t[name], t[name + "_scale_inv"] = w, s
        else:
            t[name] = bf16(a)
    if mla:
        put(f"{p}.self_attn.q_a_proj.weight", rng.normal(0, 0.2, (16, D)))
        t[f"{p}.self_attn.q_a_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=16))
        put(f"{p}.self_attn.q_b_proj.weight", rng.normal(0, 0.2, (NQ * 16, 16)))
        put(f"{p}.self_attn.kv_a_proj_with_mqa.weight", rng.normal(0, 0.2, (16 + 8, D)))
        t[f"{p}.self_attn.kv_a_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=16))
        put(f"{p}.self_attn.kv_b_proj.weight", rng.normal(0, 0.2, (NQ * (8 + 16), 16)))
        put(f"{p}.self_attn.o_proj.weight", rng.normal(0, 0.2, (D, NQ * 16)))
    else:
        put(f"{p}.self_attn.q_proj.weight", rng.normal(0, 0.25, (NQ * HD, D)))
        put(f"{p}.self_attn.k_proj.weight", rng.normal(0, 0.25, (NKV * HD, D)))
        put(f"{p}.self_attn.v_proj.weight", rng.normal(0, 0.25, (NKV * HD, D)))
        put(f"{p}.self_attn.o_proj.weight", rng.normal(0, 0.25, (D, NQ * HD)))
        if qk_norm:
            t[f"{p}.self_attn.q_norm.weight"] = bf16(1 + 0.1 * rng.normal(size=HD))
            t[f"{p}.self_attn.k_norm.weight"] = bf16(1 + 0.1 * rng.normal(size=HD))
    if bias:
        for nm, n in (("q", NQ * HD), ("k", NKV * HD), ("v", NKV * HD)):
            t[f"{p}.self_attn.{nm}_proj.bias"] = bf16(0.05 * rng.normal(size=n))
    if o_bias:
        t[f"{p}.self_attn.o_proj.bias"] = bf16(0.05 * rng.normal(size=D))
    if sinks:
        t[f"{p}.self_attn.sinks"] = bf16(rng.normal(size=NQ))
    t[f"{p}.input_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=D))
    t[f"{p}.post_attention_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=D))


def _router_rows(rng, E, hot, D):
    W = rng.normal(0, 0.3, (E, D))
    W[hot] += 4.0 * np.ones(D) / np.sqrt(D)     # expert `hot` (the TAIL expert) is reliably routed
    return W


def _dense_mlp(rng, t, p, D, FF, scale=0.3):
    t[f"{p}.mlp.gate_proj.weight"] = bf16(rng.normal(0, scale, (FF, D)))
    t[f"{p}.mlp.up_proj.weight"] = bf16(rng.normal(0, scale, (FF, D)))
    t[f"{p}.mlp.down_proj.weight"] = bf16(rng.normal(0, scale * 0.8, (D, FF)))


def write_ckpt(family: str, out: Path, seed: int = 0, geom: SynthGeom | None = None) -> Path:
    """Write the synthetic native checkpoint of `family` to `out` (sharded safetensors + index + config)."""
    G = geom or SynthGeom()
    D, V, NL, NQ, NKV, HD = G.d_model, G.vocab, G.n_layers, G.n_q, G.n_kv, G.head_dim
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = {}
    cfg = {"num_hidden_layers": NL, "hidden_size": D, "num_attention_heads": NQ, "num_key_value_heads": NKV,
           "head_dim": HD, "vocab_size": V, "rope_theta": 10000.0, "eos_token_id": G.eos_id}
    if family in DENSE_FAMILIES:
        mt = {"dense": "qwen3", "llama3": "llama", "qwen2": "qwen2", "mistral": "mistral"}[family]
        cfg.update(model_type=mt, intermediate_size=G.d_ff)
        if family == "llama3":
            cfg.update(rope_theta=500000.0, rope_scaling=dict(LLAMA31_ROPE))
        if family == "mistral":
            cfg.update(rope_theta=1000000.0, sliding_window=None)
        for li in range(NL):
            p = f"model.layers.{li}"
            _attn(rng, t, p, G, qk_norm=(family == "dense"), bias=(family == "qwen2"))
            _dense_mlp(rng, t, p, D, G.d_ff)
    elif family == "qwen3moe_fp8":
        E, FF, blk = 128, 16, (8, 16)
        cfg.update(model_type="qwen3_moe", num_experts=E, num_experts_per_tok=8, moe_intermediate_size=FF,
                   norm_topk_prob=True, quantization_config={"quant_method": "fp8", "weight_block_size": list(blk)})
        for li in range(NL):
            p = f"model.layers.{li}"
            _attn(rng, t, p, G, fp8=blk)
            t[f"{p}.mlp.gate.weight"] = bf16(_router_rows(rng, E, 127, D))
            for e in range(E):
                for nm, sh in (("gate_proj", (FF, D)), ("up_proj", (FF, D)), ("down_proj", (D, FF))):
                    w, s = fp8_block(rng.normal(0, 0.3, sh), blk)
                    t[f"{p}.mlp.experts.{e}.{nm}.weight"], t[f"{p}.mlp.experts.{e}.{nm}.weight_scale_inv"] = w, s
    elif family == "gptoss_mxfp4":
        E, FF = 32, 32
        cfg.update(model_type="gpt_oss", num_local_experts=E, experts_per_token=4, num_experts_per_tok=4,
                   intermediate_size=FF, swiglu_limit=7.0, rope_theta=150000.0, attention_bias=True,
                   rope_scaling=dict(GPTOSS_YARN))
        for li in range(NL):
            p = f"model.layers.{li}"
            _attn(rng, t, p, G, bias=True, o_bias=True, sinks=True, qk_norm=False)
            t[f"{p}.mlp.router.weight"] = bf16(_router_rows(rng, E, 31, D))
            t[f"{p}.mlp.router.bias"] = bf16(0.1 * rng.normal(size=E))
            enc = [(FMC.encode_mxfp4(rng.normal(0, 0.3, (2 * FF, D))), FMC.encode_mxfp4(rng.normal(0, 0.3, (D, FF))))
                   for _ in range(E)]
            t[f"{p}.mlp.experts.gate_up_proj_blocks"] = ("U8", np.stack([x[0][0] for x in enc]))
            t[f"{p}.mlp.experts.gate_up_proj_scales"] = ("U8", np.stack([x[0][1] for x in enc]))
            t[f"{p}.mlp.experts.gate_up_proj_bias"] = bf16(0.05 * rng.normal(size=(E, 2 * FF)))
            t[f"{p}.mlp.experts.down_proj_blocks"] = ("U8", np.stack([x[1][0] for x in enc]))
            t[f"{p}.mlp.experts.down_proj_scales"] = ("U8", np.stack([x[1][1] for x in enc]))
            t[f"{p}.mlp.experts.down_proj_bias"] = bf16(0.05 * rng.normal(size=(E, D)))
    elif family in ("glm_sigmoid_shared", "deepseek_v2_softmax"):
        E = 64
        sig = family == "glm_sigmoid_shared"
        cfg.update(model_type="deepseek_v3" if sig else "deepseek_v2", n_routed_experts=E, num_experts_per_tok=6,
                   moe_intermediate_size=16, n_shared_experts=1 if sig else 2, first_k_dense_replace=1,
                   norm_topk_prob=sig, routed_scaling_factor=1.8 if sig else 1.0,
                   scoring_func="sigmoid" if sig else "softmax", n_group=1, topk_group=1, kv_lora_rank=16,
                   q_lora_rank=16 if sig else None, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
                   intermediate_size=64)
        for li in range(NL):
            p = f"model.layers.{li}"
            if sig:
                _attn(rng, t, p, G, mla=True)
            else:
                t[f"{p}.self_attn.q_proj.weight"] = bf16(rng.normal(0, 0.2, (NQ * 16, D)))
                t[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = bf16(rng.normal(0, 0.2, (24, D)))
                t[f"{p}.self_attn.kv_a_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=16))
                t[f"{p}.self_attn.kv_b_proj.weight"] = bf16(rng.normal(0, 0.2, (NQ * 24, 16)))
                t[f"{p}.self_attn.o_proj.weight"] = bf16(rng.normal(0, 0.2, (D, NQ * 16)))
                t[f"{p}.input_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=D))
                t[f"{p}.post_attention_layernorm.weight"] = bf16(1 + 0.1 * rng.normal(size=D))
            if li == 0:
                _dense_mlp(rng, t, p, D, 64)
                continue
            t[f"{p}.mlp.gate.weight"] = bf16(_router_rows(rng, E, 63, D))
            if sig:
                t[f"{p}.mlp.gate.e_score_correction_bias"] = ("F32", (0.05 * rng.normal(size=E)).astype(np.float32))
            for e in range(E):
                for nm, sh in (("gate_proj", (16, D)), ("up_proj", (16, D)), ("down_proj", (D, 16))):
                    t[f"{p}.mlp.experts.{e}.{nm}.weight"] = bf16(rng.normal(0, 0.3, sh))
            sff = 16 * cfg["n_shared_experts"]
            for nm, sh in (("gate_proj", (sff, D)), ("up_proj", (sff, D)), ("down_proj", (D, sff))):
                t[f"{p}.mlp.shared_experts.{nm}.weight"] = bf16(rng.normal(0, 0.3, sh))
    else:
        raise ValueError(family)
    emb = rng.normal(0, 0.5, (V, D))
    emb += np.where(emb >= 0, 0.15, -0.15)            # no near-zero embedding rows
    t["model.embed_tokens.weight"] = bf16(emb)
    t["lm_head.weight"] = bf16(rng.normal(0, 0.5, (V, D)))
    t["model.norm.weight"] = bf16(1 + 0.1 * rng.normal(size=D))
    (out / "config.json").write_text(json.dumps(cfg))
    names = sorted(t)
    half = len(names) // 2
    wmap = {}
    for fn, ks in (("model-00001-of-00002.safetensors", names[:half]),
                   ("model-00002-of-00002.safetensors", names[half:])):
        FMC.write_safetensors(out / fn, {k: t[k] for k in ks})
        wmap.update({k: fn for k in ks})
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    return out
