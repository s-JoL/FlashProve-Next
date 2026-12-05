# SPDX-License-Identifier: Apache-2.0
"""The public capacity profile(s) of the ONE unified `LLM_INFERENCE_V2` circuit.

A profile is the ONLY public parameter set that fixes the static `circuit_root` and the `FPN2` container size: every
model family (Dense GQA with / without QK-Norm, QKV bias, sliding windows; Sparse MoE with FP8 / MXFP4 experts, shared
experts, attention sinks, YaRN; MLA) served under the same profile proves against the SAME descriptor, so neither the
root nor the container length reveals the architecture.  Servers, provers, benchmarks and zero-trust clients MUST
construct their envelopes from here (never ad hoc), and clients compile the root independently with
`llm_v3.compile_llm_v3_descriptor_and_root(public_env())`.

`P256` capacity (the three elite C3 families -- Qwen3-4B BF16 dense, gpt-oss-20b MXFP4 MoE, Qwen3-30B-A3B-FP8 MoE --
fit with margin):
  * `k_tile = 4096` (`d_model <= 4096`: 2560 / 2880 / 2048), `s_k_max = 4` (`d_ff <= 16384`: Qwen3-4B 9728,
    gpt-oss 2880, Qwen3-30B experts 768; the unified MoE sublayer requires a power of two), `head_dim_max = 256`
    (128 / 64 / 128; lowering it to 128 measured no prove-time gain on Qwen3-4B, committed groups are power-of-two
    packed), `max_q_heads = 64` (32 / 64 / 32), `max_layers = 64` (36 / 24 / 48);
  * `mla_kv_lat_max = mla_q_lat_max = 0`: no MLA family is in the v2.0 matrix (DeepSeek-V2-Lite left scope on
    2026-12-03), so the gated MLA latent pipelines open ONE dummy latent tile per draw instead of 64 (they were 34% of
    all committed cells for a GQA request: `atn.kvlat` + `atn.p2kvlat` ~ 620M cells).  An MLA checkpoint is refused at
    commitment time under this profile (`kv_lora_rank` exceeds the envelope); a future MLA profile only raises it;
  * `t_pad = 256` causal positions, `weight_tree_depth = 24`, `trace_tree_depth = 22`, `hist_blocks = 48`;
  * spot-check counts `m_attn = m_mlp = m_gen = 8` (development grade; the hash-grade profile only raises counts).
"""
from __future__ import annotations

from . import full_model_commit as FMC
from . import full_trace_commit as FTC

PROFILE_NAME = "P256"


def public_menv() -> FMC.ModelEnvelope:
    return FMC.ModelEnvelope(t_o=8, k_tile=4096, head_dim_max=256, s_k_max=4, weight_tree_depth=24, sys_blocks=4,
                             mla_kv_lat_max=0, mla_q_lat_max=0)


def public_env(*, m_attn: int = 8, m_mlp: int = 8, m_gen: int = 8) -> FTC.FullInferenceEnvelope:
    return FTC.FullInferenceEnvelope(menv=public_menv(), tok_bits=9, t_pad=256, max_q_heads=64, trace_tree_depth=22,
                                     dfa_tree_depth=26, dfa_state_bits=8, m_emb=256, m_attn=m_attn, m_mlp=m_mlp,
                                     m_gen=m_gen, max_dfa_vis=32, hist_blocks=48, max_layers=64)
