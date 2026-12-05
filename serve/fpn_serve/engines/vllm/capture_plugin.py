# SPDX-License-Identifier: Apache-2.0
"""Non-invasive vLLM 0.33 capture plugin: zero-synchronization taps -> staging ring -> DMA sink -> page store.

STATUS: validated end-to-end against live ``vLLM 0.33`` on RTX 6000D across dense (``Qwen3-4B``) and sparse MoE
(``gpt-oss-20b`` MXFP4, ``Qwen3-30B-A3B-FP8``) models via the C2/C3 unified benchmarks.

Design
------
* ``register_loader()`` registers ``load_format="fpn_capture"``.  It wraps the stock ``DefaultModelLoader`` (unmodified
  weights) and, only when enabled, instruments ``nn.Module`` forwards by structural introspection BEFORE
  ``torch.compile`` / CUDA-graph capture.  Disabled => no allocation, no wrapping: zero VRAM, zero overhead.
* Taps are ``torch.ops.fpn.tap*`` custom ops registered ``has_side_effect``: Dynamo/Inductor keep them, the compiled
  piecewise graphs and ``FULL_AND_PIECEWISE`` CUDA graphs replay them with ZERO Python callbacks.  Each op launches an
  NVRTC kernel (``tap_kernels.cu``) that reads the real row count / ring cursor from a device control block, so a replay
  with capture-time launch arguments still writes exactly the step's rows.
* The attention epilogue (q, o, LSE; NO K/V -- those stay in vLLM's paged cache and are referenced by block hash) is
  launched directly from the wrapped ``FlashAttentionImpl.forward`` (run once during graph capture, recorded into it).
* Per step the runner wrappers do host-only bookkeeping (reserve ring rows, stream-ordered async copy of
  ``[cursor, n_valid]``), and after the forward record an event; the DMA sink copies on its own stream behind that event.
  There is no ``synchronize`` call anywhere in ``serve/``.
* Fail closed: ring overflow poisons the step's requests and the step runs with ``n_valid = 0``; an unresolvable token
  source poisons the request.
* Fused MoE : the routed LOGICAL ``topk_ids`` are tapped through vLLM's own ``BaseRouter.capture_fn`` hook
  (the ids the fused kernel routes with) into the ``expert_ids`` slot; the fused kernel exposes no down-projection
  input, so MoE models are captured with ``capture_act=False`` (slot ``a`` dropped).  Per-layer discovery supports
  ``layer.self_attn`` / ``layer.attn`` (gpt-oss, sinks live inside the FlashAttention kernel call), shared experts
  (``shared_experts`` / ``shared_expert``; residual boundaries ``h_in`` / ``h_mid`` / ``h_L`` already include them) and
  mixed dense / MoE stacks (``expert_ids`` only on MoE layers, DeepSeek's dense ``first_k_dense_replace`` layers
  skipped cleanly).
* MLA (DeepSeek-V2/V3, GLM; vLLM 0.33 ``DeepseekV2MLAAttention.mla_attn`` = ``MultiHeadLatentAttentionWrapper`` whose
  inner ``MLAAttention`` runs ``MLACommonImpl`` from ``vllm/v1/attention/backends/mla/``) works in ``FULL_NO_KV``:
  ``MLACommonImpl.forward`` is wrapped so q (``n x n_q x (qk_nope + qk_rope)``), o (the ``n x n_q x v_head_dim``
  o_proj input) and the SAME call's native ``softmax_lse`` are tapped: decode tokens from ``_forward_decode``'s returned
  LSE, prefill tokens from ``_run_prefill_new_tokens`` (``return_softmax_lse=True`` forced; it is computed by the kernel
  anyway) merged on-GPU (``logaddexp``) with ``_compute_prefill_context``'s LSE for prefix-cached chunks, exactly as
  vLLM's own ``merge_attn_states``.  Zero ``synchronize``; any missing hook fails closed at load time and any
  unavailable LSE at run time poisons the step's requests (never a zero / reconstructed LSE).

Usage (single process, ``VLLM_ENABLE_V1_MULTIPROCESSING=0``)::

    from fpn_serve.engines.vllm import capture_plugin as cp
    cp.configure_capture(cp.CaptureConfig(tier=cp.CaptureTier.TIER_B, ring_mib=128, max_batched_tokens=512))
    llm = LLM(model, load_format="fpn_capture", max_num_batched_tokens=512, ...)
    llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker  # -> cp.install_runner(worker)
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from ...capture.ports import CaptureError, CaptureTier, ModelDims, MoEDims
from ...capture.session import CaptureConfig, CaptureSession

__all__ = ["CaptureConfig", "CaptureTier", "configure_capture", "disable_capture", "register_ops", "register_loader",
           "instrument_model", "install_runner", "get_session", "is_enabled"]

_S: dict[str, Any] = {
    "config": None,        # CaptureConfig
    "session": None,       # CaptureSession
    "launcher": None,      # TapLauncher
    "slots": [],           # list[PortSlot] indexed by the int ids baked into the traced graphs
    "slot_ids": {},        # (kind, layer) -> id
    "ops": False,
    "loader": False,
    "token_provider": None,
}


def is_enabled() -> bool:
    return _S["session"] is not None


def get_session() -> Optional[CaptureSession]:
    return _S["session"]


def configure_capture(config: CaptureConfig, token_provider: Optional[Callable[[Any, str], list[int]]] = None) -> None:
    """Set the capture config for the next model load.  ``enabled=False`` frees everything (zero VRAM)."""
    if not config.enabled:
        disable_capture()
        return
    _S["config"] = config
    _S["token_provider"] = token_provider
    register_loader()


def disable_capture() -> None:
    sess = _S["session"]
    if sess is not None:
        sess.close()
    launcher = _S["launcher"]
    if launcher is not None and hasattr(launcher, "close"):
        launcher.close()
    for k in ("config", "session", "launcher", "token_provider"):
        _S[k] = None
    _S["slots"], _S["slot_ids"] = [], {}


# ============================================================================================================ custom ops
def register_ops() -> None:
    """Register ``torch.ops.fpn.{tap,tap_pair,tap_ids}`` (idempotent; imports torch lazily)."""
    if _S["ops"]:
        return
    import torch
    from torch.fx.node import has_side_effect

    from ...capture.kernels import _load_cpp_ext

    def fake(*args):
        return None

    if _load_cpp_ext() is None:
        @torch.library.custom_op("fpn::tap", mutates_args=(), schema="(Tensor x, int slot) -> ()")
        def tap(x, slot):
            launcher = _S["launcher"]
            if launcher is not None:
                launcher.tap_port(x, _S["slots"][slot])

        @torch.library.custom_op(
            "fpn::tap_pair", mutates_args=(), schema="(Tensor res, Tensor nrm, int slot_res, int slot_nrm) -> ()"
        )
        def tap_pair(res, nrm, slot_res, slot_nrm):
            launcher = _S["launcher"]
            if launcher is not None:
                slots = _S["slots"]
                launcher.tap_residual_and_norm(res, slots[slot_res], nrm, slots[slot_nrm])

        @torch.library.custom_op(
            "fpn::tap_attn_no_kv", mutates_args=(),
            schema="(Tensor q, Tensor o, Tensor lse, int slot_q, int slot_o, int slot_lse) -> ()"
        )
        def tap_attn_no_kv(q, o, lse, slot_q, slot_o, slot_lse):
            launcher = _S["launcher"]
            if launcher is not None:
                slots = _S["slots"]
                launcher.tap_attn_no_kv(q, o, lse, slots[slot_q], slots[slot_o], slots[slot_lse])

        for op in (tap, tap_pair, tap_attn_no_kv):
            op.register_fake(fake)
    else:
        for name in ("tap", "tap_pair", "tap_attn_no_kv"):
            torch.library.register_fake(f"fpn::{name}", fake)

    @torch.library.custom_op("fpn::tap_ids", mutates_args=(), schema="(Tensor ids, int slot) -> ()")
    def _op_tap_ids(ids, slot):
        ln = _S["launcher"]
        if ln is not None:
            ln.tap_expert_ids(ids, _S["slots"][slot])

    @_op_tap_ids.register_fake
    def _op_tap_ids_fake(ids, slot):
        return None

    for op in (torch.ops.fpn.tap.default, torch.ops.fpn.tap_pair.default,
               torch.ops.fpn.tap_attn_no_kv.default, torch.ops.fpn.tap_ids.default):
        has_side_effect(op)
    _S["ops"] = True


def _sid(kind: str, layer: int) -> int:
    return _S["slot_ids"][(kind, layer)]


# ======================================================================================================= instrumentation
def _wrap_forward(mod: Any, fn: Callable[..., Any]) -> None:
    orig = mod.forward
    mod.forward = lambda *a, **k: fn(orig, *a, **k)


def _moe_router(mlp: Any) -> Any:
    """The vLLM ``BaseRouter`` of a fused-MoE block (``mlp.experts.router``), or ``None``.  Its ``capture_fn`` hook
    receives the LOGICAL ``topk_ids`` the fused kernel routes with (before any EPLB mapping)."""
    router = getattr(getattr(mlp, "experts", None), "router", None)
    return router if callable(getattr(router, "set_capture_fn", None)) else None


def _first_int(*vals: Any) -> int:
    for v in vals:
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return 0


def _attn_module(layer: Any) -> Any:
    """The decoder layer's attention block: ``layer.self_attn`` (Qwen / Llama / DeepSeek) or ``layer.attn`` (gpt-oss)."""
    sa = getattr(layer, "self_attn", None)
    if sa is None:
        sa = getattr(layer, "attn", None)
    if sa is None:
        raise NotImplementedError(f"{type(layer).__name__}: no self_attn / attn block")
    return sa


def _is_mla(sa: Any) -> bool:
    return getattr(sa, "mla_attn", None) is not None or hasattr(sa, "kv_a_proj_with_mqa")


def _inner_attn(sa: Any) -> Any:
    """The vLLM ``Attention`` module whose impl runs the kernel (``sa.attn``; MLA: ``sa.mla_attn``, unwrapping vLLM
    0.33's ``MultiHeadLatentAttentionWrapper.mla_attn`` -> the ``MLAAttention`` layer passed to ``impl.forward``)."""
    inner = getattr(sa, "mla_attn", None) if _is_mla(sa) else getattr(sa, "attn", None)
    if inner is None:
        raise NotImplementedError(f"{type(sa).__name__}: no inner attention module")
    if _is_mla(sa):
        inner = getattr(inner, "mla_attn", None) or inner
    return inner


def _shared_experts(mlp: Any) -> Any:
    for nm in ("shared_experts", "shared_expert"):
        sh = getattr(mlp, nm, None)
        if sh is not None:
            return sh
    experts = getattr(mlp, "experts", None)
    return getattr(experts, "shared_experts", None) if experts is not None else None


def _ffn_kind(mlp: Any) -> str:
    """``"dense"`` (``down_proj``) or ``"moe"`` (vLLM fused MoE with a ``BaseRouter``)."""
    if _moe_router(mlp) is not None:
        return "moe"
    if hasattr(mlp, "down_proj") and getattr(mlp, "experts", None) is None:
        return "dense"
    raise NotImplementedError(f"MLP block {type(mlp).__name__} is neither dense (down_proj) nor a vLLM fused MoE")


def _discover_dims(model: Any) -> ModelDims:
    """Per-layer structural discovery: GQA / sliding-window / sink attention (``self_attn`` or ``attn``) or MLA, and
    dense MLP, fused MoE, fused MoE + shared experts, or mixed dense / MoE stacks (DeepSeek layer 0 dense)."""
    backbone = getattr(model, "model", model)
    layers = list(backbone.layers)
    l0 = layers[0]
    sa = _attn_module(l0)
    attn = _inner_attn(sa)
    d = int(l0.input_layernorm.weight.shape[0])
    mla = _is_mla(sa)
    nq = int(_first_int(getattr(sa, "num_local_heads", None), getattr(sa, "num_heads", None),
                        getattr(attn, "num_heads", None)))
    if mla:
        nope = _first_int(getattr(sa, "qk_nope_head_dim", None))
        rope = _first_int(getattr(sa, "qk_rope_head_dim", None))
        vhd = _first_int(getattr(sa, "v_head_dim", None))
        if not (nq and nope and rope and vhd):
            raise NotImplementedError(f"cannot read MLA dims from {type(sa).__name__}")
        nkv, dh, qhd = nq, nope + rope, nope + rope
    else:
        nkv = int(_first_int(getattr(sa, "num_kv_heads", None), getattr(attn, "num_kv_heads", None)))
        dh = int(_first_int(getattr(sa, "head_dim", None), getattr(attn, "head_size", None)))
        qhd = vhd = dh
    kinds = [_ffn_kind(_ffn_of(layer)) for layer in layers]
    dff = 0
    for layer, k in zip(layers, kinds):
        if k == "dense":
            dff = int(_ffn_of(layer).down_proj.weight.shape[1])
            break
    moe = None
    moe_layers = None
    if "moe" in kinds:
        mlp = _ffn_of(layers[kinds.index("moe")])
        experts = mlp.experts
        routed = getattr(experts, "routed_experts", None)
        n_exp = _first_int(getattr(experts, "global_num_experts", None), getattr(routed, "global_num_experts", None),
                           getattr(mlp, "n_routed_experts", None))
        top_k = _first_int(getattr(experts, "top_k", None), getattr(routed, "top_k", None))
        d_exp = _first_int(getattr(experts, "intermediate_size_per_partition", None),
                           getattr(routed, "intermediate_size_per_partition", None))
        if not (n_exp and top_k and d_exp):
            raise NotImplementedError(f"cannot read MoE dims from {type(experts).__name__} "
                                      f"(n_experts={n_exp}, top_k={top_k}, d_expert={d_exp})")
        sh = _shared_experts(mlp)
        n_sh = 0
        if sh is not None:
            dp = getattr(sh, "down_proj", None)
            sh_w = int(dp.weight.shape[1]) if dp is not None and hasattr(dp, "weight") else d_exp
            n_sh = max(1, -(-sh_w // d_exp))
        moe = MoEDims(n_exp, top_k, d_exp, n_sh)
        flags = tuple(k == "moe" for k in kinds)
        moe_layers = None if all(flags) else flags
    return ModelDims(len(layers), d, nq, nkv, dh, dff, moe, type(model).__name__, moe_layers, qhd, vhd,
                     1 if mla else 0)


def _ffn_of(layer: Any) -> Any:
    ffn = getattr(layer, "mlp", None)
    if ffn is None:
        ffn = getattr(layer, "block_sparse_moe", None)
    if ffn is None:
        raise NotImplementedError(f"{type(layer).__name__}: no mlp block")
    return ffn


def instrument_model(model: Any, config: CaptureConfig, device: Any) -> CaptureSession:
    """Structural, model-agnostic instrumentation of a decoder-only dense Transformer (``model.model.layers``)."""
    import torch

    from ...capture.kernels import TapLauncher

    dims = _discover_dims(model)
    if dims.moe is not None and config.capture_act:
        raise CaptureError("fused MoE has no down-projection input boundary to tap: configure capture_act=False")
    full_tier = config.tier in (CaptureTier.FULL_NO_KV, CaptureTier.FULL_NO_KV_ACT)
    if dims.attn_kind == 1 and full_tier:
        _check_mla_hooks()                               # fail closed BEFORE allocating anything
    sess = CaptureSession.create(dims, config, backend="cuda", device=str(device))
    lay = sess.layout
    _S["session"] = sess
    _S["slots"] = list(lay.slots)
    _S["slot_ids"] = {(s.kind, s.layer): i for i, s in enumerate(lay.slots)}
    _S["launcher"] = TapLauncher(sess.ring.backend, lay.row_u16, _S["slots"])

    register_ops()
    tap, tap_pair = torch.ops.fpn.tap.default, torch.ops.fpn.tap_pair.default
    backbone = getattr(model, "model", model)
    layers = list(backbone.layers)
    L = len(layers)
    full = config.tier in (CaptureTier.FULL_NO_KV, CaptureTier.FULL_NO_KV_ACT)
    norms = lay.has("x_f", L)

    def mk_norm1(l: int) -> Callable[..., Any]:
        h_in, x_attn = _sid("h_in", l), _sid("x_attn", l) if norms else -1
        def norm1(of: Any, x: Any, residual: Any = None) -> Any:
            if residual is None:                         # layer 0: x IS the embedding / residual stream
                tap(x, h_in)
                out = of(x)
                if norms:
                    tap(out, x_attn)
                return out
            out = of(x, residual)
            if norms:
                tap_pair(out[1], out[0], h_in, x_attn)
            else:
                tap(out[1], h_in)
            return out
        return norm1

    def mk_norm2(l: int) -> Callable[..., Any]:
        h_mid, x_mlp = _sid("h_mid", l), _sid("x_mlp", l) if norms else -1
        def norm2(of: Any, x: Any, residual: Any) -> Any:
            out = of(x, residual)
            if norms:
                tap_pair(out[1], out[0], h_mid, x_mlp)
            else:
                tap(out[1], h_mid)
            return out
        return norm2

    def mk_act(l: int) -> Callable[..., Any]:
        slot = _sid("a", l)
        def act(of: Any, x: Any) -> Any:
            out = of(x)
            tap(out, slot)
            return out
        return act

    tap_ids = torch.ops.fpn.tap_ids.default

    def mk_ids(l: int) -> Callable[..., Any]:
        slot = _sid("expert_ids", l)
        def ids(topk_ids: Any) -> None:                  # vLLM BaseRouter.capture_fn: the routed logical top-k ids
            tap_ids(topk_ids, slot)
        return ids

    for l, layer in enumerate(layers):
        if full:
            inner_a = _inner_attn(_attn_module(layer))
            inner_a._fpn_attn_slots = (_sid("q", l), _sid("o", l), _sid("lse", l))
            if dims.attn_kind == 1:
                impl = getattr(inner_a, "impl", None)
                if impl is None or not getattr(impl, "can_return_lse_for_decode", False):
                    raise CaptureError(
                        f"MLA capture: layer {l} impl {type(impl).__name__} lacks native decode LSE (fail closed)"
                    )
                impl.need_to_return_lse_for_decode = True
                _patch_mla_decode_cls(type(impl))
        _wrap_forward(layer.input_layernorm, mk_norm1(l))
        if lay.has("h_mid", l):
            _wrap_forward(layer.post_attention_layernorm, mk_norm2(l))
        if lay.has("a", l):
            _wrap_forward(_ffn_of(layer).act_fn, mk_act(l))
        if lay.has("expert_ids", l):
            _moe_router(_ffn_of(layer)).set_capture_fn(mk_ids(l))

    h_L, x_f = _sid("h_L", L), _sid("x_f", L) if norms else -1

    def final_norm(of: Any, x: Any, residual: Any = None) -> Any:
        if residual is None:
            tap(x, h_L)
            out = of(x)
            if norms:
                tap(out, x_f)
            return out
        out = of(x, residual)
        if norms:
            tap_pair(out[1], out[0], h_L, x_f)
        else:
            tap(out[1], h_L)
        return out

    _wrap_forward(backbone.norm, final_norm)
    if full:
        if dims.attn_kind == 1:
            _patch_mla_attention()
        else:
            _patch_flash_attention()
            _patch_flashinfer_attention()
    return sess


_MLA_ST: dict[str, Any] = {"on": False, "dec": None, "new": None, "ctx": None, "fail": False}


def _mla_classes() -> tuple[Any, Any, Any]:
    try:
        from vllm.model_executor.layers.attention import mla_attention as MLAA
    except Exception as e:  # noqa: BLE001
        raise CaptureError(f"MLA capture: vllm.model_executor.layers.attention.mla_attention unavailable ({e})") from e
    attn_cls = getattr(MLAA, "MLAAttention", None)
    base_cls = getattr(MLAA, "MLACommonBaseImpl", None)
    impl_cls = getattr(MLAA, "MLACommonImpl", None)
    if attn_cls is None or base_cls is None or impl_cls is None:
        raise CaptureError("MLA capture: MLAAttention / MLACommonBaseImpl / MLACommonImpl not found")
    return attn_cls, base_cls, impl_cls


def _check_mla_hooks() -> None:
    attn_cls, base_cls, _ = _mla_classes()
    missing = []
    if not callable(getattr(attn_cls, "forward_impl", None)):
        missing.append("MLAAttention.forward_impl")
    if not callable(getattr(base_cls, "forward_mha", None)):
        missing.append("MLACommonBaseImpl.forward_mha")
    if missing:
        raise CaptureError(f"MLA capture: missing hooks {missing}: native softmax_lse tap unavailable")


def _poison_inflight(reason: str) -> None:
    sess = _S["session"]
    if sess is None:
        return
    for rid in list(getattr(sess, "scheduled", {}) or {}):
        h = sess.store.handle(rid)
        if h is not None:
            h.poison(reason)


def _lse_heads_first(lse: Any, nq: int) -> Any:
    """Normalise a native MLA softmax_lse to FlashAttention's ``(n_heads, n_tokens)`` float32 layout: FA varlen
    ``(H, n)`` / ``(n, H)``, FlashMLA ``(B, H, s_q)`` / ``(B, s_q, H)``.  ``None`` if the layout is not recognised."""
    if lse is None:
        return None
    x = lse.float()
    if x.dim() == 3:
        if x.shape[1] == nq:
            x = x.permute(1, 0, 2).reshape(nq, -1)
        elif x.shape[2] == nq:
            x = x.permute(2, 0, 1).reshape(nq, -1)
        else:
            return None
    elif x.dim() == 2:
        if x.shape[0] != nq:
            if x.shape[1] != nq:
                return None
            x = x.t()
    else:
        return None
    return x.contiguous()


def _patch_mla_decode_cls(sub_cls: Any) -> None:
    """Wrap concrete ``MLACommonImpl.forward_mqa`` subclass once so decode LSE is captured in natural log."""
    import math

    if hasattr(sub_cls, "_fpn_orig_forward_mqa"):
        return
    orig_mqa = getattr(sub_cls, "forward_mqa", None)
    if not callable(orig_mqa):
        raise CaptureError(f"MLA capture: {sub_cls.__name__} lacks forward_mqa")
    sub_cls._fpn_orig_forward_mqa = orig_mqa
    ln2 = math.log(2.0)

    def forward_mqa(self: Any, *a: Any, **kw: Any) -> Any:
        out = orig_mqa(self, *a, **kw)
        if _MLA_ST["on"]:
            lse = out[1] if isinstance(out, tuple) and len(out) >= 2 else None
            if lse is not None and not getattr(self, "lse_base_on_e", True):
                lse = lse.float() * ln2
            _MLA_ST["dec"] = lse
            _MLA_ST["fail"] = _MLA_ST["fail"] or lse is None
        return out

    sub_cls.forward_mqa = forward_mqa


def _patch_mla_attention() -> None:
    """Wrap vLLM 0.33 ``MLAAttention.forward_impl`` + ``MLACommonBaseImpl.forward_mha`` (shared across FlashMLA /
    FlashAttn-MLA / FlashInfer-MLA / Triton-MLA / CUTLASS-MLA backends) so q, the ``o_proj`` input (post-``v_up_proj``
    for decode, direct for prefill) and the SAME call's native natural-log ``softmax_lse`` are tapped (no K/V / latent
    cache).  Decode rows come first in vLLM's reordered batch, then prefill rows; prefix-cached prefill merges
    new-token and context-chunk LSEs on-GPU via ``logaddexp``."""
    import torch

    _check_mla_hooks()
    attn_cls, base_cls, _ = _mla_classes()
    if not hasattr(attn_cls, "_fpn_orig_forward_impl"):
        attn_cls._fpn_orig_forward_impl = attn_cls.forward_impl
    if not hasattr(base_cls, "_fpn_orig_forward_mha"):
        base_cls._fpn_orig_forward_mha = base_cls.forward_mha
        if callable(getattr(base_cls, "_compute_prefill_context", None)):
            base_cls._fpn_orig_compute_prefill_context = base_cls._compute_prefill_context

    orig_fwd_impl = attn_cls._fpn_orig_forward_impl
    orig_fwd_mha = base_cls._fpn_orig_forward_mha
    orig_ctx = getattr(base_cls, "_fpn_orig_compute_prefill_context", None)
    tap_attn = torch.ops.fpn.tap_attn_no_kv.default
    st = _MLA_ST

    def _wrap_prefill_backend_cls(pb_cls: Any) -> None:
        if hasattr(pb_cls, "_fpn_orig_run_prefill"):
            return
        orig_run = pb_cls.run_prefill_new_tokens
        pb_cls._fpn_orig_run_prefill = orig_run

        def run_prefill_new_tokens(self: Any, *a: Any, **kw: Any) -> Any:
            if not st["on"]:
                return orig_run(self, *a, **kw)
            a_l = list(a)
            if "return_softmax_lse" in kw or len(a_l) < 4:
                want = bool(kw.get("return_softmax_lse", False))
                kw["return_softmax_lse"] = True
            else:
                want = bool(a_l[3])
                a_l[3] = True
            res = orig_run(self, *a_l, **kw)
            out_t, lse_t = (res[0], res[1]) if isinstance(res, tuple) and len(res) >= 2 else (res, None)
            st["new"] = lse_t
            st["fail"] = st["fail"] or lse_t is None
            return (out_t, lse_t) if want else out_t

        pb_cls.run_prefill_new_tokens = run_prefill_new_tokens

    def forward_mha(self: Any, q: Any, kv_c_normed: Any, k_pe: Any, kv_c_and_k_pe_cache: Any,
                    attn_metadata: Any, *a: Any, **kw: Any) -> Any:
        if st["on"] and attn_metadata is not None and getattr(attn_metadata, "prefill", None) is not None:
            pb = getattr(attn_metadata.prefill, "prefill_backend", None)
            if pb is not None:
                _wrap_prefill_backend_cls(type(pb))
        return orig_fwd_mha(self, q, kv_c_normed, k_pe, kv_c_and_k_pe_cache, attn_metadata, *a, **kw)

    def _compute_prefill_context(self: Any, *a: Any, **kw: Any) -> Any:
        res = orig_ctx(self, *a, **kw)
        if st["on"]:
            st["ctx"] = res[1] if isinstance(res, tuple) and len(res) >= 2 else None
            st["fail"] = st["fail"] or st["ctx"] is None
        return res

    def forward_impl(self: Any, q: Any, k_c_normed: Any, k_pe: Any, kv_cache: Any, attn_metadata: Any,
                     output: Any, *a: Any, **kw: Any) -> Any:
        slots = getattr(self, "_fpn_attn_slots", None)
        prev = dict(st)
        st.update(on=slots is not None and is_enabled(), dec=None, new=None, ctx=None, fail=False)
        try:
            ret = orig_fwd_impl(self, q, k_c_normed, k_pe, kv_cache, attn_metadata, output, *a, **kw)
            if st["on"] and attn_metadata is not None:
                o = ret if ret is not None else output
                nq = int(getattr(self, "num_heads", q.shape[1] if q.dim() == 3 else 0))
                parts = []
                if st["dec"] is not None:
                    parts.append(_lse_heads_first(st["dec"], nq))
                if st["new"] is not None:
                    pn = _lse_heads_first(st["new"], nq)
                    if st["ctx"] is not None and pn is not None:
                        pc = _lse_heads_first(st["ctx"], nq)
                        pn = None if pc is None or pc.shape != pn.shape else torch.logaddexp(pn, pc)
                    parts.append(pn)
                if st["fail"] or not parts or any(p is None for p in parts):
                    _poison_inflight("MLA native softmax_lse unavailable for this step (fail closed)")
                else:
                    lse = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                    n = lse.shape[-1]
                    tap_attn(q.reshape(q.shape[0], -1)[:n], o.reshape(o.shape[0], -1)[:n], lse, *slots)
            return ret
        finally:
            st.update(prev)

    attn_cls.forward_impl = forward_impl
    base_cls.forward_mha = forward_mha
    if orig_ctx is not None:
        base_cls._compute_prefill_context = _compute_prefill_context


def apply_attention_sinks_(out_nhd: Any, lse_keys_hn: Any, sinks: Any) -> Any:
    """In place: turn a keys-only attention result into the attention-sink result.  `out_nhd` (N, H, D) is the
    keys-only softmax-weighted V, `lse_keys_hn` (H, N) its natural-log LSE, `sinks` (H,) the per-head sink logits:
    o_sink = o_keys * Z / (Z + e^sink) = o_keys * sigmoid(lse_keys - sink).  Returns lse_tot (H, N)."""
    import torch
    snk = sinks.float().reshape(-1, 1)                                             # (H, 1)
    scale = torch.sigmoid(lse_keys_hn.float() - snk).transpose(0, 1).unsqueeze(-1)  # (N, H, 1)
    out_nhd.copy_((out_nhd.float() * scale).to(out_nhd.dtype))
    return torch.logaddexp(lse_keys_hn.float(), snk)


def _flashinfer_decode_ignores_sinks() -> bool:
    """FlashInfer versions on which `BatchDecodeWithPagedKVCacheWrapper.run(..., return_lse=True, sinks=...)` was
    MEASURED to ignore the sinks (the capture hook then applies them exactly); any other version fails closed."""
    try:
        import flashinfer
        return str(getattr(flashinfer, "__version__", "")).startswith("0.7.2")
    except Exception:  # noqa: BLE001
        return False


def _patch_flashinfer_attention() -> None:
    """Wrap vLLM 0.33 ``FlashInferImpl`` (used e.g. for ``gpt-oss-20b`` attention sinks + SWA on Blackwell ``sm_120``)
    so prefill (``BatchPrefillWithPagedKVCacheWrapper`` / ``BatchAttentionWithAttentionSinkWrapper``) and decode
    (``BatchDecodeWithPagedKVCacheWrapper``) BOTH return native natural-log ``lse_tot`` in ``(H, N)`` layout inside
    FULL + PIECEWISE CUDA Graphs.  XQA decode (which does not support returning LSE, per vLLM's own DCP guard) is
    automatically reverted to native FlashInfer decode whenever capture is enabled."""
    import math
    import torch

    try:
        from vllm.v1.attention.backends import flashinfer as FIB
    except Exception:  # noqa: BLE001
        return

    tap_attn = torch.ops.fpn.tap_attn_no_kv.default
    ln2 = math.log(2.0)

    # 1. Disable XQA decode when capture is enabled (exact same fallback vLLM applies for `self.use_dcp`)
    mb_cls = FIB.FlashInferMetadataBuilder
    if not hasattr(mb_cls, "_fpn_orig_init"):
        mb_cls._fpn_orig_init = mb_cls.__init__
        orig_mb_init = mb_cls._fpn_orig_init

        def mb_init(self: Any, *a: Any, **kw: Any) -> Any:
            orig_mb_init(self, *a, **kw)
            if _S["config"] is not None and _S["config"].enabled:
                if getattr(self, "use_xqa", False) or getattr(self, "use_trtllm_decode_attention", False):
                    self.use_trtllm_decode_attention = False
                    self.flashinfer_trtllm_api_decode_kernel = None
                    self.use_xqa = False

        mb_cls.__init__ = mb_init

    # 2. Wrap prefill (incl. BatchAttentionWithAttentionSinkWrapper) & decode wrappers + FlashInferImpl.forward
    pref_cls = FIB.BatchPrefillWithPagedKVCacheWrapper
    dec_cls = FIB.BatchDecodeWithPagedKVCacheWrapper
    impl_cls = FIB.FlashInferImpl
    if hasattr(impl_cls, "_fpn_orig_forward"):
        return

    pref_cls._fpn_orig_run = pref_cls.run
    dec_cls._fpn_orig_run = dec_cls.run
    impl_cls._fpn_orig_forward = impl_cls.forward
    orig_pref_run = pref_cls._fpn_orig_run
    orig_dec_run = dec_cls._fpn_orig_run
    orig_fi_fwd = impl_cls._fpn_orig_forward
    st: dict[str, Any] = {"on": False, "pref": None, "dec": None}

    def pref_run(self: Any, *a: Any, **kw: Any) -> Any:
        if not st["on"]:
            return orig_pref_run(self, *a, **kw)
        want = bool(kw.get("return_lse", False))
        kw["return_lse"] = True
        kw.setdefault("lse_base", "ln")
        kw.setdefault("lse_layout", "HN")
        out_t, lse_t = orig_pref_run(self, *a, **kw)
        st["pref"] = lse_t
        return (out_t, lse_t) if want else out_t

    def dec_run(self: Any, *a: Any, **kw: Any) -> Any:
        if not st["on"]:
            return orig_dec_run(self, *a, **kw)
        want = bool(kw.get("return_lse", False))
        kw["return_lse"] = True
        out_t, lse_t = orig_dec_run(self, *a, **kw)
        # FlashInfer BatchDecodeWithPagedKVCacheWrapper returns (N, H) in log2 -> convert to (H, N) natural log.
        lse_hn = lse_t.float().transpose(0, 1) * ln2
        sinks = kw.get("sinks")
        if sinks is not None:
            # Attention sinks: with capture on, XQA is off and this decode kernel (return_lse=True) IGNORES `sinks`
            # for BOTH the output and the LSE (measured on gpt-oss-20b, sm120, flashinfer 0.7.2.post1: decode o matched
            # the keys-only softmax to 5e-3 and missed the sink output by 8-83 %, while the sink PREFILL wrapper is
            # exact).  Apply the sink exactly, in place, so the engine computes the model's own attention:
            #   o_sink = o_keys * Z / (Z + e^sink) = o_keys * sigmoid(lse_keys - sink),  lse_tot = logaddexp(lse_keys, sink)
            if not _flashinfer_decode_ignores_sinks():
                raise CaptureError("FlashInfer decode sink semantics unverified for this version (fail closed)")
            lse_hn = apply_attention_sinks_(out_t, lse_hn, sinks)
        st["dec"] = lse_hn.contiguous()
        return (out_t, lse_t) if want else out_t

    def fi_forward(self: Any, layer: Any, query: Any, key: Any, value: Any, kv_cache: Any, attn_metadata: Any,
                   output: Any = None, *args: Any, **kwargs: Any) -> Any:
        slots = getattr(layer, "_fpn_attn_slots", None)
        prev = dict(st)
        st.update(on=slots is not None and is_enabled(), pref=None, dec=None)
        try:
            ret = orig_fi_fwd(self, layer, query, key, value, kv_cache, attn_metadata,
                              output=output, *args, **kwargs)
            if st["on"] and attn_metadata is not None and output is not None:
                parts = [p for p in (st["dec"], st["pref"]) if p is not None]
                if not parts:
                    _poison_inflight("FlashInfer native softmax_lse unavailable for this step (fail closed)")
                else:
                    lse = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                    n = lse.shape[-1]
                    q_tap = query[:n] if query.shape[0] > n else query
                    o_tap = output[:n] if output.shape[0] > n else output
                    tap_attn(q_tap, o_tap, lse, *slots)
            return ret
        finally:
            st.update(prev)

    pref_cls.run = pref_run
    dec_cls.run = dec_run
    impl_cls.forward = fi_forward


def _patch_flash_attention() -> None:
    """Wrap ``FlashAttentionImpl.forward`` so q, o and the *same call's* LSE are tapped (no K/V).  The kernel call is
    unchanged except that it also returns the softmax LSE it computes anyway."""
    from vllm.v1.attention.backends import flash_attn as FAB

    import torch

    tap_attn = torch.ops.fpn.tap_attn_no_kv.default
    kern = FAB._FA4_DENSE_ATTENTION_KERNEL
    impl_cls = FAB.FlashAttentionImpl
    if not hasattr(kern, "_fpn_orig_kernel"):
        kern._fpn_orig_kernel = kern.kernel
        impl_cls._fpn_orig_forward = impl_cls.forward
    original_kernel = kern._fpn_orig_kernel
    original_forward = impl_cls._fpn_orig_forward
    active = False
    lse = None

    def kernel(*a: Any, **kw: Any) -> Any:
        nonlocal lse
        if not active:
            return original_kernel(*a, **kw)
        kw["return_softmax_lse"] = True
        result = original_kernel(*a, **kw)
        lse = result[1]
        return result[0]

    def forward(self: Any, layer: Any, query: Any, key: Any, value: Any, kv_cache: Any, attn_metadata: Any,
                output: Any = None, *args: Any, **kwargs: Any) -> Any:
        nonlocal active, lse
        slots = getattr(layer, "_fpn_attn_slots", None)
        prev_active, prev_lse = active, lse
        active, lse = slots is not None and is_enabled(), None
        try:
            ret = original_forward(self, layer, query, key, value, kv_cache, attn_metadata,
                                   output=output, *args, **kwargs)
            if lse is not None and output is not None:
                # the kernel ran on query[:num_actual_tokens]: its LSE covers only those tokens, while query / output
                # may be the padded (CUDA-graph / chunked-prefill) buffers -- tap the rows the LSE covers (the tap
                # kernel writes only the step's n_valid <= num_actual_tokens rows from the control block anyway)
                n = lse.shape[-1]
                if query.shape[0] > n:
                    query, output = query[:n], output[:n]
                tap_attn(query, output, lse, *slots)
            return ret
        finally:
            active, lse = prev_active, prev_lse

    kern.kernel = kernel
    impl_cls.forward = forward


# ================================================================================================================ loader
def register_loader() -> None:
    if _S["loader"]:
        return
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader

    @register_model_loader("fpn_capture")
    class FpnCaptureModelLoader(DefaultModelLoader):
        def __init__(self, load_config: LoadConfig):
            extra = dict(load_config.model_loader_extra_config or {})
            if "fpn_capture" in extra:                       # optional per-LLM override of the module-level config
                _S["config"] = CaptureConfig.from_dict(extra.pop("fpn_capture"))
            super().__init__(LoadConfig(
                load_format="auto", download_dir=load_config.download_dir, model_loader_extra_config=extra,
                ignore_patterns=load_config.ignore_patterns, use_tqdm_on_load=load_config.use_tqdm_on_load,
                pt_load_map_location=load_config.pt_load_map_location, device=load_config.device))

        def load_model(self, vllm_config: Any, model_config: Any, prefix: str = "") -> Any:
            model = super().load_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)
            cfg = _S["config"]
            if cfg is not None and cfg.enabled:
                instrument_model(model, cfg, next(model.parameters()).device)
                # Isolate vLLM's torch.compile AOT cache per capture layout so an un-instrumented stock graph
                # (or a different capture_norm_outputs/capture_act layout) is NEVER loaded from cache!
                cc = getattr(vllm_config, "compilation_config", None)
                if cc is not None and hasattr(cc, "cache_dir"):
                    from pathlib import Path
                    import tempfile
                    tag = f"fpn_{cfg.tier.value}_n{int(cfg.capture_norm_outputs)}_a{int(cfg.capture_act)}"
                    base = Path(cc.cache_dir) if cc.cache_dir else (Path(tempfile.gettempdir()) / "fpn_vllm_aot_cache")
                    cc.cache_dir = str(base / tag)
            return model

    _S["loader"] = True


# ============================================================================================================== runner
def _default_tokens(runner: Any, rid: str) -> list[int]:
    st = getattr(runner, "requests", {}).get(rid)
    if st is None:
        raise CaptureError(f"request {rid!r} unknown to the runner")
    return list(st.prompt_token_ids) + list(getattr(st, "output_token_ids", []))


def _null_span(sess: CaptureSession) -> Any:
    from ...capture.ring import Span

    return Span(sess.ring.write_wp, 0)


def install_runner(worker: Any) -> str:
    """Wrap ``prepare_inputs`` / ``execute_model`` of the worker's model runner: reserve ring rows + publish the control
    block before the forward, record the step event after it.  Host-only, stream-ordered, no sync.

    Token ids (for the page hash chain) come from ``token_provider(runner, request_id)``; the default reads
    ``runner.requests[rid]`` (prompt + output tokens).  A request whose tokens cannot be resolved is poisoned."""
    sess = _S["session"]
    if sess is None:
        raise CaptureError("capture is not enabled (configure_capture + load_format='fpn_capture' first)")
    runner = worker.model_runner
    backend = sess.ring.backend
    sess.sink.start()                        # without a live drain the ring fills after a few steps and capture is poisoned
    o_prep, o_exec = runner.prepare_inputs, runner.execute_model
    o_sample = getattr(runner, "sample_tokens", None)
    pend: dict[str, Any] = {"step": None}
    req_tokens: dict[str, list[int]] = {}
    req_computed: dict[str, int] = {}
    custom_tok = _S["token_provider"]

    def _get_tokens(rid: str) -> list[int]:
        if custom_tok is not None:
            return custom_tok(runner, rid)
        if rid in req_tokens:
            return req_tokens[rid]
        return _default_tokens(runner, rid)

    def _resolve_deferred(rid: str, pos: int, n: int) -> Optional[tuple[int, ...]]:
        toks = req_tokens.get(rid)
        if toks is None or len(toks) < pos + n:
            return None
        return tuple(toks[pos:pos + n])

    def _release_req_tokens(rid: str) -> None:
        req_tokens.pop(rid, None)
        req_computed.pop(rid, None)

    sess.sink.token_resolver = _resolve_deferred
    sess.sink.on_settled = _release_req_tokens
    runner._fpn_req_tokens = req_tokens              # exposed for bounded-memory / leak auditing in tests

    def _record_sampled(out: Any) -> None:
        if out is None:
            return
        rids_o = getattr(out, "req_ids", None)
        stoks_o = getattr(out, "sampled_token_ids", None)
        if not rids_o or not stoks_o:
            return
        for rid, tids in zip(rids_o, stoks_o):
            if rid in req_tokens and tids:
                req_tokens[rid].extend(int(t) for t in tids)

    def _wrap_async_out(out: Any) -> Any:
        if out is None:
            return out
        if getattr(out, "req_ids", None) and getattr(out, "sampled_token_ids", None):
            _record_sampled(out)
            return out
        orig_get = getattr(out, "get_output", None)
        if callable(orig_get) and not getattr(out, "_fpn_wrapped", False):
            def _get_output(*ga: Any, **gk: Any) -> Any:
                res = orig_get(*ga, **gk)
                _record_sampled(res)
                return res
            out.get_output = _get_output
            out._fpn_wrapped = True
        return out

    def _segments(rids: list[str], qsl: list[int]) -> list[tuple]:
        segs: list[tuple] = []
        for i, rid in enumerate(rids):
            n = qsl[i + 1] - qsl[i]
            if n <= 0:
                continue
            try:
                if rid not in sess.scheduled:
                    if rid in req_computed:
                        computed = req_computed[rid]
                    else:
                        st = getattr(runner, "requests", {}).get(rid)
                        computed = int(getattr(st, "num_computed_tokens", 0)) if st is not None else 0
                    if computed % 16:
                        raise CaptureError("prefix hit is not page aligned (block_size != 16?)")
                    sess.register_request(rid, _get_tokens(rid)[:computed])
                pos = sess.scheduled[rid]
                all_toks = _get_tokens(rid)
                toks = all_toks[pos:pos + n]
                if len(toks) != n:
                    if rid in req_tokens and custom_tok is None:
                        # Async scheduling: sampled token arrives via AsyncModelRunnerOutput.get_output() off critical path
                        segs.append((rid, n, pos))
                        continue
                    raise CaptureError(f"token source returned {len(toks)} < {n} tokens at pos={pos}")
            except Exception as e:                                # noqa: BLE001 - poison, never crash the engine
                h = sess.store.handle(rid)
                if h is not None:
                    h.poison(f"token resolution failed: {e}")
                toks = [0] * n
                sess.scheduled[rid] = sess.scheduled.get(rid, 0) + n
                segs.append((rid, toks))
                continue
            segs.append((rid, toks))
        return segs

    def prepare_inputs(*a: Any, **k: Any) -> Any:
        ib = o_prep(*a, **k)
        pend["step"] = None
        try:
            n_req = int(ib.num_reqs)
            rids = list(ib.req_ids[:n_req])
            qsl = [int(x) for x in ib.query_start_loc_np[:n_req + 1]]
        except Exception:                                          # noqa: BLE001 - unknown batch layout: capture nothing
            backend.begin_step(_null_span(sess), 0)
            return ib
        step = sess.begin_step(_segments(rids, qsl))
        if step is None:                                           # overflow: requests poisoned; taps write nothing
            backend.begin_step(_null_span(sess), 0)
        else:
            backend.begin_step(step.span, step.span.n_rows)
            pend["step"] = step
        return ib

    def execute_model(*a: Any, **k: Any) -> Any:
        so = a[0] if a else k.get("scheduler_output")
        if so is not None:
            for nr in getattr(so, "scheduled_new_reqs", ()) or ():
                rid = nr.req_id
                ptoks = getattr(nr, "prompt_token_ids", None)
                if ptoks is not None:
                    req_tokens[rid] = list(ptoks)
                    req_computed[rid] = int(getattr(nr, "num_computed_tokens", 0))
            done = list(getattr(so, "finished_req_ids", ()) or ())  # finished before this step => after all their rows
            if done:
                sess.finish_requests(done)
        out = o_exec(*a, **k)
        step, pend["step"] = pend["step"], None
        if step is not None and not k.get("dummy_run"):
            sess.end_step(step, backend.end_step())
        return _wrap_async_out(out)

    runner.prepare_inputs = prepare_inputs
    runner.execute_model = execute_model
    if o_sample is not None:
        def sample_tokens(*a: Any, **k: Any) -> Any:
            return _wrap_async_out(o_sample(*a, **k))
        runner.sample_tokens = sample_tokens
    return f"{type(runner).__module__}.{type(runner).__name__}"
