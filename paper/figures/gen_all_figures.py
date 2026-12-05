#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the six figures of FlashProve-Next as vector PDF (paper) and SVG (README, guide).

Every measured number is read from a checked-in JSON receipt under ``benchmarks/``.  Nothing
measured is typed into this file.

    python3 paper/figures/gen_all_figures.py                      # writes PDF + SVG
    python3 paper/figures/gen_all_figures.py --preview-dir DIR    # also writes PNG previews
    python3 paper/figures/gen_all_figures.py --check              # verify outputs are current

Required: one ``benchmarks/**/c3_*.json`` with ``unified_circuit_root`` and ``families[]`` (the
unified-circuit receipt).  It drives the shared-root claim of Figure 3, the MoE card of Figure 2,
the descriptor size and cost panel of Figure 6, and the ``Uni*`` macros.  The script refuses to run
without it rather than draw a stale figure.

Optional receipts are picked up automatically when they exist:

* ``benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json`` -- its ``honest_runs`` join the
  verification ranges of Figures 1 and 6.
* ``benchmarks/**/c3_*.json``  -- further models.  Any object that carries ``model`` and either
  ``throughput_bench`` (same layout as the C2 receipt) or ``summary`` with ``*_tok_per_s`` keys
  adds a group to Figure 5.  ``honest_runs`` entries (same layout as C1) join Figures 1 and 6.
* ``benchmarks/**/c4_*.json``  -- a ``prover_stage_breakdown_s`` mapping (stage name to seconds)
  replaces the coarse phase chart in the right panel of Figure 6.

The script fails if any label leaves its box, leaves the page, or overlaps another label.
Requires matplotlib (``pip install matplotlib``).
"""
from __future__ import annotations

import argparse
import filecmp
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

try:
    import matplotlib
except ImportError:  # pragma: no cover
    sys.exit("gen_all_figures.py needs matplotlib: pip install matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "figures"
DOC_FIG_DIR = ROOT / "docs" / "figures"
BENCH = ROOT / "benchmarks"

# Okabe-Ito accents on a warm academic base.
INK = "#1a1a1a"
MUTED = "#5c5c5c"
RULE = "#d6d3cc"
PAPER = "#ffffff"
BLUE = "#0072B2"
GREEN = "#009E73"
VERM = "#D55E00"
ORANGE = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
TINT = {BLUE: "#eef6fb", GREEN: "#edf8f4", VERM: "#fcf0e8", ORANGE: "#fdf6e6",
        MUTED: "#f5f4f1", PURPLE: "#faf0f5", INK: "#f5f4f1", SKY: "#eef8fd"}
TEXT_ON = {BLUE: "#005a8c", GREEN: "#007354", VERM: "#a94a00", ORANGE: "#8a5f00",
           MUTED: "#4a4a4a", PURPLE: "#96487a", INK: INK, SKY: "#1d6f9c"}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",          # identical glyph geometry on every viewer
    "svg.hashsalt": "flashprove-next",
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.7,
    "text.color": INK,
})


# ---------------------------------------------------------------------------- data
# Weight formats of the released checkpoints.  These are properties of the public checkpoints, not
# measurements, so the receipts do not carry them.
PRECISION = {"Qwen3-0.6B": "BF16", "Qwen3-4B": "BF16", "gpt-oss-20b": "MXFP4", "Qwen3-30B-A3B-FP8": "FP8"}

def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional(prefix: str) -> list[tuple[Path, dict]]:
    return [(p, _load(p)) for p in sorted(BENCH.glob(f"**/{prefix}_*.json"))]


class Data:
    def __init__(self) -> None:
        self.c1 = _load(BENCH / "prover/results/c1_full_model_rtx6000d.json")
        self.c2 = _load(BENCH / "prover/results/c2_live_vllm_closed_loop_rtx6000d.json")
        self.frontier = _load(BENCH / "certified/results/frontier_calibrate_rtx6000d.json")
        self.honest = {
            name: _load(BENCH / f"certified/results/honest--{name}.json")
            for name in ("Qwen3-0.6B", "Llama-3.2-1B-Instruct")
        }
        self.cheats = _load(BENCH / "certified/results/cheats--Qwen3-0.6B.json")
        self.c3 = _optional("c3")
        self.c4 = _optional("c4")
        # Optional later receipts: a unified-circuit dense C1 rerun.  (A further c3_*.json such
        # as c3_python_honest_3fam_rtx6000d.json is already picked up by the c3 glob above.)
        p = BENCH / "prover/results/c1_unified_qwen3_4b_rtx6000d.json"
        self.c1_unified = _load(p) if p.exists() else None
        self.unified = self._unified()

    def _unified(self) -> dict:
        """The primary unified-circuit receipt: prefer explicit pure-Python prover_engine='python'."""
        best = None
        best_score = (-1, -1)
        for _, blob in self.c3:
            fams = [f for f in blob.get("families", []) if isinstance(f, dict)]
            if blob.get("unified_circuit_root") and fams and all(
                    k in f for f in fams for k in ("model", "commit_s", "trace_build_s", "prove_s")):
                is_py = 1 if all(f.get("prover_engine") == "python" for f in fams) else 0
                score = (is_py, len(fams))
                if score > best_score:
                    best = blob
                    best_score = score
        if best is None:
            raise SystemExit("no unified-circuit receipt (benchmarks/**/c3_*.json with families[] "
                             "and unified_circuit_root) found; refusing to draw stale figures")
        return best

    def unified_families(self) -> list[dict]:
        return [f for f in self.unified["families"] if isinstance(f, dict)]

    def unified_same_root(self) -> bool:
        root = self.unified["unified_circuit_root"]
        fams = self.unified_families()
        return (all(f.get("circuit_root") == root for f in fams)
                and len({f.get("container_bytes") for f in fams}) == 1
                and bool(self.unified.get("summary", {}).get("identical_circuit_root_and_size", True)))

    # -- verification latency across every honest proof with all three timings
    def honest_proofs(self) -> list[dict]:
        runs = list(self.c1["honest_runs"])
        if self.c1_unified is not None:
            runs += self.c1_unified.get("honest_runs", [])
        live = [v for v in self.c2["live_api_scenarios"].values() if "rust_ms" in v]
        live += self.c2["live_api_scenarios"]["S1_concurrent_and_prefix_cache"]["requests"]
        runs += [{"model": self.c2["model"], **r} for r in live]
        for _, blob in self.c3:
            runs += blob.get("honest_runs", [])
            for fam in blob.get("families", []):
                if isinstance(fam, dict):
                    vdict = fam.get("verifier") if isinstance(fam.get("verifier"), dict) else fam.get("verify")
                    if isinstance(vdict, dict):
                        runs.append({**fam, **vdict})
                    else:
                        runs.append(fam)
            for mod in blob.get("models", []):
                if isinstance(mod, dict):
                    if isinstance(mod.get("verify"), dict):
                        runs.append({**mod, **mod["verify"]})
                    else:
                        runs.append(mod)
        out = []
        for r in runs:
            rust = r.get("rust_verify_ms", r.get("rust_ms"))
            wasm = r.get("wasm_verify_ms", r.get("wasm_ms"))
            py = r.get("python_verify_ms", r.get("python_ms"))
            if None not in (rust, wasm, py):
                out.append({"rust": rust, "wasm": wasm, "python": py, "prove_s": r.get("prove_s"),
                            "model": r.get("model")})
        return out

    def honest_models(self) -> list[str]:
        """Checkpoints behind the honest proofs, smallest dense first, in first-seen order."""
        seen: list[str] = []
        for r in self.honest_proofs():
            m = r.get("model")
            if isinstance(m, str) and m not in seen:
                seen.append(m)
        return seen

    def verify_range(self, key: str) -> tuple[float, float]:
        vals = [r[key] for r in self.honest_proofs()]
        return min(vals), max(vals)

    def c2_requests(self) -> list[dict]:
        sc = self.c2["live_api_scenarios"]
        out = list(sc["S1_concurrent_and_prefix_cache"]["requests"])
        out += [v for v in sc.values() if "prove_s" in v]
        return out

    def throughput_models(self) -> list[dict]:
        """One record per model with a live-serving throughput measurement."""
        recs: list[dict] = []

        def take(obj: dict, source: str) -> None:
            name = obj.get("model")
            if not isinstance(name, str):
                return
            modes: dict[str, float] = {}
            tb = obj.get("throughput_bench")
            if isinstance(tb, dict):
                for key, val in tb.items():
                    if isinstance(val, dict) and "gen_tok_per_s" in val:
                        modes[key] = float(val["gen_tok_per_s"])
            summ = obj.get("summary")
            if isinstance(summ, dict):
                for key in ("stock_r32", "fpn_capture", "fpn_full_online_cpre", "live_http_server_cpre"):
                    if f"{key}_tok_per_s" in summ:
                        modes.setdefault(
                            "fpn_capture_cudagraph" if key == "fpn_capture" else key,
                            float(summ[f"{key}_tok_per_s"]))
            for raw_k, mode_k in (
                ("stock_r32_tok_per_s", "stock_r32"),
                ("stock_tok_per_s", "stock_r32"),
                ("fpn_capture_tok_per_s", "fpn_capture_cudagraph"),
                ("online_capture_tok_per_s", "fpn_capture_cudagraph"),
                ("online_cpre_tok_per_s", "fpn_full_online_cpre"),
                ("live_http_server_cpre_tok_per_s", "live_http_server_cpre"),
            ):
                if raw_k in obj and obj[raw_k] is not None:
                    modes.setdefault(mode_k, float(obj[raw_k]))
            if "stock_r32" in modes and len(modes) > 1:
                recs.append({"model": name, "modes": modes, "source": source})

        take(self.c2, "c2")
        for path, blob in self.c3:
            before = len(recs)
            take(blob, path.name)
            for key in ("models", "runs", "results", "families"):
                seq = blob.get(key)
                if isinstance(seq, dict):
                    seq = [dict(v, model=v.get("model", k)) for k, v in seq.items() if isinstance(v, dict)]
                for item in seq or []:
                    if isinstance(item, dict):
                        take(item, path.name)
            if len(recs) == before:
                print(f"note: {path.name} has no throughput record that Figure 5 understands", file=sys.stderr)
        out: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for r in recs:
            tag = "live vLLM" if r["source"] == "c2" else "unified"
            key = (r["model"], tag)
            if key in seen:
                continue
            seen.add(key)
            label = f"{r['model']} ({tag})" if len(recs) > 1 else r["model"]
            out.append({**r, "label": label})
        return out

    def stage_breakdown(self) -> tuple[str, dict[str, float]] | None:
        for path, blob in reversed(self.c4):
            sb = blob.get("prover_stage_breakdown_s")
            if isinstance(sb, dict) and sb:
                return path.name, {str(k): float(v) for k, v in sb.items()}
        return None

    def attack(self, prefix: str) -> list[dict]:
        src = self.c1_unified if self.c1_unified is not None else self.c1
        return [a for a in src["cheating_matrix"] if a["attack"].startswith(prefix)]


# ---------------------------------------------------------------------------- drawing
class Canvas:
    """A page in points with the origin at the top left.  Every label is layout-checked."""

    def __init__(self, width_in: float, height_in: float, name: str) -> None:
        self.name = name
        self.w = width_in * 72.0
        self.h = height_in * 72.0
        self.fig = plt.figure(figsize=(width_in, height_in), facecolor=PAPER)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(self.h, 0)
        self.ax.axis("off")
        self.boxed: list[tuple[Text, tuple[float, float, float, float]]] = []

    def rect(self, x, y, w, h, *, fill=PAPER, edge=RULE, lw=0.8, r=4.0, dash=False, z=1.0):
        patch = FancyBboxPatch(
            (x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
            boxstyle=f"round,pad={r},rounding_size={r}", linewidth=lw, edgecolor=edge,
            facecolor=fill, linestyle=(0, (4, 2.5)) if dash else "-", zorder=z)
        self.ax.add_patch(patch)
        return (x, y, w, h)

    def bar(self, x, y, w, h, color, z=2.0):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=z))

    def text(self, x, y, s, size=7.6, *, color=INK, weight="normal", ha="left", va="center",
             box=None, style="normal", z=5.0):
        t = self.ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                         zorder=z, fontstyle=style, linespacing=1.38)
        if box is not None:
            self.boxed.append((t, box))
        return t

    def line(self, pts, *, color=INK, lw=0.9, dash=False, head=False, z=2.0):
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
        self.ax.add_patch(PathPatch(
            MPath(pts, codes), fill=False, edgecolor=color, linewidth=lw, zorder=z,
            linestyle=(0, (3.5, 2.2)) if dash else "-", capstyle="butt", joinstyle="round"))
        if head:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            ang = math.atan2(y1 - y0, x1 - x0)
            size, spread = 5.6, 0.40
            tri = [(x1, y1),
                   (x1 - size * math.cos(ang - spread), y1 - size * math.sin(ang - spread)),
                   (x1 - size * math.cos(ang + spread), y1 - size * math.sin(ang + spread)),
                   (x1, y1)]
            self.ax.add_patch(PathPatch(
                MPath(tri, [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]),
                facecolor=color, edgecolor=color, linewidth=0.4, zorder=z + 0.1))

    def badge(self, x, y, label, color, r=7.0):
        self.ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="white", linewidth=0.9, zorder=6))
        self.text(x, y + 0.2, label, 7.4, color="white", weight="bold", ha="center", z=7)

    def chip(self, x, y, label, color, *, width, size=6.6, height=12.0):
        box = self.rect(x, y, width, height, fill=TINT[color], edge=color, lw=0.7, r=3.0, z=3)
        self.text(x + width / 2, y + height / 2 + 0.2, label, size, color=TEXT_ON[color],
                  weight="bold", ha="center", box=box, z=6)


def check_layout(fig, name: str, boxed=()) -> None:
    """Fail on any label outside its box, outside the page, or on top of another label."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    # Tick labels that matplotlib creates outside the view limits are invisible in the output.
    hidden: set[int] = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not ax.axison or not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    hidden.update((id(tick.label1), id(tick.label2)))
    texts = [t for t in texts if id(t) not in hidden]
    ext = {id(t): t.get_window_extent(renderer) for t in texts}
    problems: list[str] = []
    for t in texts:
        b = ext[id(t)]
        if b.x0 < page.x0 - 0.5 or b.y0 < page.y0 - 0.5 or b.x1 > page.x1 + 0.5 or b.y1 > page.y1 + 0.5:
            problems.append(f"off page: {t.get_text()!r}")
    for t, (x, y, w, h) in boxed:
        b = ext[id(t)]
        (ax0, ay0), (ax1, ay1) = t.axes.transData.transform([(x, y), (x + w, y + h)])
        lo_x, hi_x = sorted((ax0, ax1))
        lo_y, hi_y = sorted((ay0, ay1))
        over = max(lo_x - b.x0, b.x1 - hi_x, lo_y - b.y0, b.y1 - hi_y)
        if over > -1.0:
            pts = over * 72.0 / fig.dpi
            problems.append(f"does not fit its box ({pts:+.1f} pt): {t.get_text()!r}")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            p, q = ext[id(a)], ext[id(b)]
            dx = min(p.x1, q.x1) - max(p.x0, q.x0)
            dy = min(p.y1, q.y1) - max(p.y0, q.y0)
            if dx > 1.0 and dy > 1.0:
                problems.append(f"overlap: {a.get_text()!r} / {b.get_text()!r}")
    if problems:
        raise SystemExit(f"{name}: layout check failed\n  " + "\n  ".join(problems))


def _fmt_ms(lo: float, hi: float) -> str:
    return f"{lo:,.0f}–{hi:,.0f} ms"


def _fmt_s(lo: float, hi: float) -> str:
    return f"{lo / 1000:.2f}–{hi / 1000:.2f} s"


# ---------------------------------------------------------------------------- Figure 1
def fig1(d: Data) -> Canvas:
    cv = Canvas(7.2, 7.02, "fig1_system_protocol")
    c2 = d.c2
    summ = c2["summary"]
    reqs = d.c2_requests()
    prove_lo = min(r["prove_s"] for r in reqs)
    prove_hi = max(r["prove_s"] for r in reqs)
    receipt = summ["max_online_receipt_bytes"]
    proof_bytes = reqs[0]["proof_bytes"]
    commit_s = c2["operator_reconciliation"]["commit_build_s"]
    n_scalars = c2["operator_reconciliation"]["hf_total_scalars"]

    xc, xs, xp = 78.0, 264.0, 441.0
    for x, w, title, sub, col in (
        (xc, 138, "Client", "CPU or WASM32 · no weights", BLUE),
        (xs, 170, "Serving engine", "vLLM on GPU", GREEN),
        (xp, 138, "Prover daemon", "GPU, after the reply", ORANGE),
    ):
        box = cv.rect(x - w / 2, 6, w, 31, fill=TINT[col], edge=col, lw=1.1)
        cv.text(x, 16, title, 9.0, weight="bold", ha="center", color=TEXT_ON[col], box=box)
        cv.text(x, 28.5, sub, 6.8, ha="center", color=MUTED, box=box)
        cv.line([(x, 37), (x, 392)], color=RULE, lw=1.0, dash=True, z=0.5)

    def phase(y, label):
        t = cv.text(10, y, label, 6.6, weight="bold", color=MUTED)
        cv.fig.canvas.draw()
        end = cv.ax.transData.inverted().transform(t.get_window_extent().p1)[0]
        t.set_bbox(dict(facecolor=PAPER, edgecolor="none", pad=1.5))
        cv.line([(end + 7, y), (cv.w - 6, y)], color=RULE, lw=0.7, z=0.6)

    def step(x, y, w, h, n, lines, col):
        box = cv.rect(x - w / 2, y, w, h, fill=PAPER, edge=col, lw=1.0, z=3)
        cv.badge(x - w / 2 + 1, y + 1, str(n), col, r=6.8)
        cv.text(x, y + h / 2, "\n".join(lines), 7.0, ha="center", box=box)

    def message(x0, x1, y, top, bottom=None, col=INK):
        sign = 1 if x1 > x0 else -1
        cv.line([(x0 + 2 * sign, y), (x1 - 2 * sign, y)], color=col, lw=1.2, head=True, z=3.5)
        mid = (x0 + x1) / 2
        t = cv.text(mid, y - 6.0, top, 6.9, ha="center", color=INK, weight="bold")
        t.set_bbox(dict(facecolor=PAPER, edgecolor="none", pad=0.8))
        if bottom:
            u = cv.text(mid, y + 7.0, bottom, 6.5, ha="center", color=MUTED)
            u.set_bbox(dict(facecolor=PAPER, edgecolor="none", pad=0.8))

    phase(48, "OFFLINE · ONCE PER MODEL RELEASE")
    step(xs, 60, 170, 42, 1, ["Salted tree over every weight → model_id",
                              f"{c2['model']}, live serving run:",
                              f"{n_scalars:,} scalars · {commit_s:.0f} s"], GREEN)
    step(xc, 60, 138, 42, 2, ["Pin model_id from the", "release channel; compile",
                              "circuit_root locally"], BLUE)

    phase(114, "ONLINE · PER REQUEST")
    message(xc, xs, 134, "request tokens")
    step(xs, 143, 170, 54, 3, ["Native bf16 inference: full CUDA", "graphs, prefix cache, GPU sampler",
                               "Zero-sync capture → PageStore", "→ trace_root → C_pre"], GREEN)
    message(xs, xc, 217, f"reply + {receipt} B receipt", "C_pre, trace_root, St_new")

    phase(238, "CHALLENGE · AFTER THE COMMITMENT")
    step(xc, 248, 138, 31, 4, ["Draw fresh random c_ext", "(only after seeing C_pre)"], BLUE)
    message(xc, xp, 296, "c_ext (one shot; a replay is refused)")

    phase(314, "PROVE · ASYNCHRONOUS, OFF THE SERVING PATH")
    step(xp, 324, 150, 54, 5, ["spot_seed = H(C_pre ‖ c_ext)", "picks the checked positions,",
                               "layers, heads and tiles;", f"prove: {prove_lo:.0f}–{prove_hi:.0f} s"], ORANGE)
    message(xp, xc, 389, f"FPN2 proof · {proof_bytes:,} B, fixed size", "pulled when ready")

    phase(407, "VERIFY · NO GPU, NO WEIGHTS")
    rows = [("Rust CLI", *d.verify_range("rust"), _fmt_ms),
            ("WASM32 (wasmtime)", *d.verify_range("wasm"), _fmt_ms),
            ("Pure Python", *d.verify_range("python"), _fmt_s)]
    gate = d.c2["verifier_gate_ms"] / 1000
    for i, (label, lo, hi, fmt) in enumerate(rows):
        x = 10 + i * 124
        box = cv.rect(x, 418, 116, 30, fill=TINT[BLUE], edge=BLUE, lw=0.9)
        cv.text(x + 58, 427.5, label, 6.9, ha="center", weight="bold", color=TEXT_ON[BLUE], box=box)
        cv.text(x + 58, 440, fmt(lo, hi), 7.6, ha="center", box=box)
    box = cv.rect(386, 418, 123, 30, fill=TINT[GREEN], edge=GREEN, lw=1.1)
    cv.text(447.5, 427.5, "Same verdict required", 6.9, ha="center", weight="bold",
            color=TEXT_ON[GREEN], box=box)
    cv.text(447.5, 440, "VERIFIED / REJECTED", 7.6, ha="center", box=box)

    models = d.honest_models()
    cv.text(10, 462, f"Verifier ranges over all {len(d.honest_proofs())} honest proofs on the RTX 6000D host, checkpoints "
                     f"{', '.join(models[:-1])} and {models[-1]};",
            6.5, color=MUTED)
    cv.text(10, 474, f"verifier budget {gate:.0f} s.  Proving time in step 5: {len(reqs)} live {c2['model']} requests "
                     f"(development draw budget {d.c1['envelope']['m_attn']} + {d.c1['envelope']['m_mlp']} + "
                     f"{d.c1['envelope']['m_gen']}).",
            6.5, color=MUTED)
    cv.text(10, 486, f"Receipt ≤ 1 KiB on the response path.  Optional multi-turn state_blob: "
                     f"{summ['constant_state_blob_bytes']:,} B, constant size, encrypted.",
            6.5, color=MUTED)
    cv.text(10, 498, "A withheld or missing proof is a failed audit: the client must count it against the provider.",
            6.5, color=MUTED)
    return cv


# ---------------------------------------------------------------------------- Figure 2
def fig2(d: Data) -> Canvas:
    cv = Canvas(7.2, 8.05, "fig2_welded_circuit")
    env = d.c1["envelope"]
    lx, lw = 10.0, 310.0
    mid = lx + lw / 2

    def node(y, h, title, lines, col, chip=None, chip_col=None):
        box = cv.rect(lx, y, lw, h, fill=TINT[col], edge=col, lw=1.0)
        cv.text(lx + 9, y + 10.5, title, 7.9, weight="bold", color=TEXT_ON[col], box=box)
        cv.text(lx + 9, y + 19.0, "\n".join(lines), 6.8, va="top", box=box)
        if chip:
            cv.chip(lx + lw - 98, y + 4.5, chip, chip_col or col, width=92, size=6.2)
        return (y, y + h)

    def down(y0, y1):
        cv.line([(mid, y0 + 0.5), (mid, y1 - 0.5)], color=INK, lw=1.3, head=True)

    cv.text(lx, 11, "One welded path from public tokens to emitted tokens", 9.6, weight="bold")

    n1 = node(24, 42, "Token chain (sp_tok)",
              ["hidden system · history · request · hidden CoT · reply · stop",
               "bound to the public request and reply by a Horner digest"], MUTED)
    n2 = node(78, 33, "Embedding",
              ["h_in[t, 0] = embed_tokens[token t]"], BLUE, "EVERY POSITION")
    down(n1[1], n2[0])

    # per-layer bracket
    cv.rect(lx - 4, 119, lw + 8, 253, fill="none", edge=INK, lw=0.7, r=6, dash=True, z=0.8)
    n3 = node(135, 76, "Attention over the full causal prefix",
              ["RMSNorm → Q, K, V projections → QK-Norm → RoPE",
               "all committed KV pages for positions 0 … t",
               "softmax weights and log-sum-exp match the value",
               "recorded from the engine's FlashAttention call",
               "one drawn producer position welds K, V to its input"], BLUE,
              f"{env['m_attn']} DRAWS / PROOF", ORANGE)
    down(n2[1], n3[0])
    n4 = node(222, 31, "Residual weld", ["h_mid − h_in ≈ W_o · o_attn"], PURPLE)
    down(n3[1], n4[0])
    n5 = node(264, 53, "SwiGLU MLP",
              ["RMSNorm → W_gate·x and W_up·x → SwiGLU → a_mlp",
               "W_down covers every K-chunk of a_mlp",
               "(no column is truncated)"], BLUE,
              f"{env['m_mlp']} DRAWS / PROOF", ORANGE)
    down(n4[1], n5[0])
    n6 = node(328, 31, "Residual weld", ["h_in[t, l+1] − h_mid ≈ Σ W_down · a_mlp"], PURPLE)
    down(n5[1], n6[0])
    cv.text(lx + lw - 6, 365.5, "repeated for every layer l = 0 … L−1", 6.5, ha="right", color=MUTED,
            style="italic")

    n7 = node(384, 44, "Output head",
              ["final RMSNorm → logit of the emitted token matches",
               "lm_head[token] · x_final within a fixed band"], BLUE,
              f"{env['m_gen']} DRAWS / PROOF", ORANGE)
    down(n6[1] + 8, n7[0])
    n8 = node(440, 33, "Constrained decoding",
              ["strict JSON-Schema byte automaton"], GREEN, "EVERY VISIBLE TOKEN")
    down(n7[1], n8[0])

    # ---- right column: where each cost-cutting cheat meets the circuit
    rx, rw = 354.0, 156.0
    cv.text(rx, 11, "Where each cheat breaks", 9.6, weight="bold")

    def card(y, h, letter, title, lines, col, targets, dash=False):
        box = cv.rect(rx, y, rw, h, fill=PAPER if not dash else TINT[MUTED], edge=col, lw=1.2, dash=dash)
        cv.badge(rx + 1, y + 1, letter, col, r=7.2)
        cv.text(rx + 12, y + 11, title, 7.5, weight="bold", color=TEXT_ON[col], box=box)
        cv.text(rx + 8, y + 20, "\n".join(lines), 6.6, va="top", box=box)
        for i, (ty, tx_off) in enumerate(targets):
            bend = rx - 7 - tx_off
            cv.line([(rx, y + 11), (bend, y + 11), (bend, ty), (lx + lw + 1, ty)],
                    color=col, lw=0.9, dash=True, head=True, z=1.8)

    def rej(prefixes):
        rows = [r for pre in prefixes for r in d.attack(pre)]
        return f"Dense matrix: {sum(1 for r in rows if r['rejected'])}/{len(rows)} rejected"

    card(24, 68, "A", "Model swap",
         ["Another model answers under", "the committed model_id.",
          "Weight openings must match.", rej(("A1_cross_model", "A2_"))], VERM, [(150, 12)])
    card(104, 68, "B", "int4 one projection",
         ["k, v, o, up or down proj,", "quantized in all layers.",
          "Projection bands overflow.", rej(("A3",))], VERM, [(166, 6), (292, 6)])
    card(184, 68, "C", "Layer skip",
         ["Middle 50 % of layers", "bypassed, then the reply is",
          "regenerated. Welds break.", rej(("A5",))], VERM, [(240, 0), (346, 0)])
    card(264, 68, "D", "Context truncation",
         ["First 50 % of the prompt", "evicted from the KV cache.",
          "Full-prefix sum disagrees.", rej(("A6",))], VERM, [(196, 16)])
    moe = _moe_rejections(d)
    topk = moe["topk"]
    extra = [f"{moe[k][0]}/{moe[k][1]} {label}" for k, label in (
        ("int4", "int4 back-half experts"), ("sinks", "attention sinks dropped"),
        ("fp8", "FP8 scale tampered"), ("other", "other MoE cheats")) if moe[k][1]]
    for hit, n in moe["spot"]:
        extra.append(f"{hit}/{hit} hits on an int4 tail expert")
        extra.append(f"  (spot check: {hit} of {n} draws hit)")
    card(344, 129, "E", "MoE expert dropping",
         ["Fewer active experts than the",
          f"committed top-k ({', '.join(moe['topk_names'])}).",
          f"Unified MoE: {topk[0]}/{topk[1]} rejected.",
          "Same matrix also rejects:"] + [f"  {e}" for e in extra], VERM, [(300, 12)])

    c1_src = d.c1_unified if d.c1_unified is not None else d.c1
    summ = c1_src["summary"]
    env_txt = f"{env['m_attn']} + {env['m_mlp']} + {env['m_gen']}"
    half_a, half_m = env["m_attn"] // 2, env["m_mlp"] // 2
    box = cv.rect(10, 485, 500, 62, fill=TINT[ORANGE], edge=ORANGE, lw=1.0)
    cv.text(19, 496, "Read the guarantee as a spot check", 7.8, weight="bold", color=TEXT_ON[ORANGE], box=box)
    cv.text(19, 505,
            "Attention, MLP and output checks open a few units chosen after the commitment.  The development draw\n"
            f"budget is {env_txt} per proof, with attention and MLP draws split {half_a} + {half_m} between prompt and decode\n"
            "positions.  A cheat that changes every layer is hit by almost any draw; a cheat confined to a few units\n"
            "can be missed.  Nothing here checks how each reply token was sampled: that is outside the v2.0 circuit.",
            6.7, va="top", box=box)
    fams = d.unified_families()
    moe_models = [f["model"] for f in fams if f.get("kind") == "moe"]
    esc = summ.get("escaped_attacks") or []
    esc_note = f" ({len(esc)} int4 spot-check escape)" if esc else ""
    lbl = "Unified dense matrix (Qwen3-4B / 0.6B)" if d.c1_unified is not None else "Dense matrix (Qwen3-0.6B / Qwen3-4B)"
    cv.text(10, 558, f"{lbl}: {summ['attacks_rejected']}/{summ['attacks_total']} dishonest proofs "
                     f"rejected{esc_note}; {summ['honest_passed']}/{summ['honest_total']} honest proofs accepted.",
            6.7, color=MUTED)
    cv.text(10, 570, f"Unified MoE ({' / '.join(moe_models)}, same root): {moe['all'][0]}/{moe['all'][1]} "
                     "cheats refused by the honest prover and rejected by all three verifiers.",
            6.7, color=MUTED)
    return cv


def _moe_rejections(d: Data) -> dict:
    """Count MoE cheats across unified receipts sharing the released circuit_root."""
    buckets: dict[str, list[bool]] = {k: [] for k in ("topk", "int4", "sinks", "fp8", "other", "all")}
    topk_names: list[str] = []
    spot: list[tuple[int, int]] = []
    root = d.unified["unified_circuit_root"]
    seen_cheats: set[tuple[str, str]] = set()
    for _, blob in d.c3:
        if blob.get("unified_circuit_root") != root:
            continue
        for fam in blob.get("families", []):
            if not isinstance(fam, dict):
                continue
            model = str(fam.get("model", ""))
            for name, c in (fam.get("cheats") or {}).items():
                if not isinstance(c, dict) or (model, name) in seen_cheats:
                    continue
                seen_cheats.add((model, name))
                ok = bool(c.get("honest_prover_refused")) and bool(c.get("forged_rejected_by_rust_wasm_python"))
                low = name.lower()
                if low.startswith("top") and "_to_top" in low:
                    key = "topk"
                    a, b = low.split("_to_")
                    topk_names.append(f"{a[3:]}→{b[3:]}")
                elif low.startswith("int4_back_half"):
                    key = "int4"
                elif isinstance(c.get("spot_check_protocol"), dict):
                    sp = c["spot_check_protocol"]
                    if not (ok and sp.get("every_hit_refused")):
                        raise SystemExit(f"spot-checked cheat {name} not refused on every hit")
                    spot.append((int(sp["n_hit"]), int(sp["n_challenges"])))
                    buckets["all"].append(ok)
                    continue
                elif "sink" in low:
                    key = "sinks"
                elif low.startswith("fp8"):
                    key = "fp8"
                else:
                    key = "other"
                buckets[key].append(ok)
                buckets["all"].append(ok)
    if not buckets["topk"]:
        raise SystemExit("unified receipt has no top-k expert-dropping cheat under families[].cheats")
    out: dict = {k: (sum(v), len(v)) for k, v in buckets.items()}
    out["topk_names"] = topk_names
    out["spot"] = spot
    return out


# ---------------------------------------------------------------------------- Figure 3
def fig3(d: Data) -> Canvas:
    cv = Canvas(7.2, 4.72, "fig3_zk_boundary")
    s = d.c2["live_api_scenarios"]
    c1s = d.c1["summary"]
    run = d.c1["honest_runs"][0]
    proof_bytes = run["proof_bytes"]
    blob = d.c2["summary"]["constant_state_blob_bytes"]

    def column(x, w, title, sub, col, groups):
        cv.rect(x, 6, w, 228, fill=TINT[col], edge=col, lw=1.2, r=6)
        cv.text(x + 10, 19, title, 9.2, weight="bold", color=TEXT_ON[col])
        cv.text(x + 10, 32, sub, 6.7, color=MUTED)
        y = 43.0
        for head, items in groups:
            h = 19.0 + 11.0 * len(items)
            box = cv.rect(x + 7, y, w - 14, h, fill=PAPER, edge=RULE, lw=0.8)
            cv.text(x + 15, y + 10, head, 7.3, weight="bold", color=TEXT_ON[col], box=box)
            for i, item in enumerate(items):
                cv.text(x + 15, y + 21.5 + 11.0 * i, item, 6.7, box=box)
            y += h + 6.0

    column(8, 204, "Public", "what the caller already has, plus salted anchors", BLUE, [
        ("A standard chat API returns", [
            "request tokens · visible reply tokens",
            "finish reason",
            "max_tokens · temperature · top_p"]),
        ("Protocol anchors (32 B each)", [
            "model_id · trace_root · C_pre",
            "St_prev → St_new (conversation chain)",
            "nonces · c_ext · schema root"]),
        ("Capacity profile", [
            "context and token bounds",
            "→ one static circuit_root"]),
    ])
    column(308, 204, "Hidden", "witness, salted commitments, fixed-size container", VERM, [
        ("The model", [
            "weights and quantization scales",
            "layer count, widths, head layout",
            "dense or MoE topology, precision",
            "eos, tool-end and think-end token IDs"]),
        ("The conversation", [
            "system prompt text and length",
            "chain-of-thought text, past turns"]),
        ("The execution", [
            "activations, KV cache, attention weights",
            "logits over the vocabulary"]),
    ])

    box = cv.rect(229, 76, 62, 92, fill=PAPER, edge=INK, lw=1.1)
    cv.text(260, 91, "FPN2", 8.6, weight="bold", ha="center", box=box)
    cv.text(260, 122, f"{proof_bytes:,} B\nfixed size\nzero padded", 6.7, ha="center", box=box)
    cv.text(260, 154, "+ receipt", 6.7, ha="center", color=MUTED, box=box)
    cv.line([(307, 122), (292, 122)], color=VERM, lw=1.6, head=True)
    cv.line([(228, 122), (213, 122)], color=BLUE, lw=1.6, head=True)

    # evidence strip
    y0 = 242.0
    uni = d.unified
    fams = d.unified_families()
    kinds = {"dense": "dense", "moe": "MoE"}
    names = [f"{f['model']} ({PRECISION.get(f['model'], '')} {kinds.get(f.get('kind'), f.get('kind', ''))})".replace("( ", "(")
             for f in fams]
    mib = fams[0]["container_bytes"] / 2**20
    root = uni["unified_circuit_root"][:8]
    if d.unified_same_root():
        first = [f"✓ {', '.join(names[:-1])}",
                 f"    and {names[-1]} share one",
                 f"    byte-identical unified circuit descriptor",
                 f"    (circuit_root {root}…) and a fixed {mib:g} MiB container"]
    else:
        first = ["✗ unified-circuit families do not share one circuit_root"]
    items = first + [
        ("✓ the stop-token ID is absent from the public inputs" if c1s["pub_bytes_zero_eos_leak"]
         else "✗ stop-token ID found in the public inputs"),
        f"✓ prior-turn CoT absent from the next turn; state_blob {blob:,} B",
    ]
    assert s["S3_multiturn_zero_cot_leak"]["turn1_pub_bin_zero_prior_cot_verified"]
    open_items = [
        "• concrete prover-byte ZK simulator (abstract Lean only)",
        "• timing, refusals, and withheld proofs",
        "    are not covered by any zero-knowledge argument",
        "• reply-token sampling (outside the v2.0 circuit)",
    ]
    h = 24 + 10.6 * max(len(items), len(open_items))
    box = cv.rect(8, y0, 250, h, fill=TINT[GREEN], edge=GREEN, lw=1.0)
    cv.text(17, y0 + 11, "Checked by measurement", 7.6, weight="bold", color=TEXT_ON[GREEN], box=box)
    for i, item in enumerate(items):
        cv.text(17, y0 + 24 + 10.6 * i, item, 6.3, box=box)
    box = cv.rect(264, y0, 248, h, fill=TINT[ORANGE], edge=ORANGE, lw=1.0)
    cv.text(273, y0 + 11, "Not yet established", 7.6, weight="bold", color=TEXT_ON[ORANGE], box=box)
    for i, item in enumerate(open_items):
        cv.text(273, y0 + 24 + 10.6 * i, item, 6.3, box=box)
    return cv


# ---------------------------------------------------------------------------- Figure 4
def _honest_max(d: Data, model: str, op: str) -> float:
    vals = [v["max_ratio"] for k, v in d.honest[model]["summary"].items()
            if k.split("|")[1] == "gemm" and k.split("|")[2] == op]
    return max(vals)


def _expert_records(model: dict) -> list[dict]:
    return [v for v in (model.get("moe_experts") or {}).values() if isinstance(v, dict)]


def frontier_totals(d: Data) -> tuple[int, int]:
    blocks = bad = 0
    for m in d.frontier["models"]:
        blocks += m["gemm"]["blocks"]
        bad += m["gemm"]["honest_bad_blocks"]
        for e in _expert_records(m):
            blocks += e["blocks"]
            bad += e["honest_bad_blocks"]
    return blocks, bad


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.7, labelsize=6.8)


def fig4(d: Data) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 6.0), facecolor=PAPER)
    fig.text(0.012, 0.976, "(a) Observed error ÷ certified radius, per operator (Qwen3-0.6B)",
             fontsize=8.8, fontweight="bold")
    ax = fig.add_axes((0.085, 0.585, 0.665, 0.335))
    _style_axes(ax)
    ops = [("QKV", "QKV"), ("ATT", "Attention"), ("OPROJ", "o_proj"), ("GU", "gate/up"),
           ("DOWN", "down"), ("N1", "norm 1"), ("N2", "norm 2")]
    ax.set_yscale("log")
    ax.set_ylim(0.2, 2e7)
    ax.set_xlim(-0.6, len(ops) - 0.4)
    ax.set_xticks(range(len(ops)), [lbl for _, lbl in ops])
    ax.set_yticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7])
    ax.set_ylabel("|error| / radius  (log scale)", fontsize=7.2)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axhspan(0.2, 1.0, color=TINT[GREEN], zorder=0)
    ax.axhline(1.0, color=INK, lw=1.1, zorder=1)
    for y in (10, 100, 1e3, 1e4, 1e5, 1e6):
        ax.axhline(y, color=RULE, lw=0.5, zorder=0.5)
    ax.text(6.35, 0.42, "accepted band", fontsize=6.6, color=TEXT_ON[GREEN], ha="right", va="center")

    res = d.cheats["results"]
    series = [("subst", "model swap", INK, "D"), ("int4", "int4 weights", VERM, "s"),
              ("fp8w", "fp8 weights", ORANGE, "^"), ("skipA", "skip attention", PURPLE, "v"),
              ("skipB", "skip layers, zero chain", SKY, "P"), ("kv_trunc", "KV truncation", BLUE, "X")]
    offs = [-0.27, -0.165, -0.06, 0.06, 0.165, 0.27]
    for (key, _lbl, col, mk), off in zip(series, offs):
        xs, ys = [], []
        for i, (op, _) in enumerate(ops):
            if res[key]["block_bad_frac"].get(op, 0.0) > 0.0:
                xs.append(i + off)
                ys.append(res[key]["median_max_ratio"][op])
        ax.plot(xs, ys, mk, color=col, ms=5.2, mec="white", mew=0.5, ls="none", zorder=4)
    floor = min(res[key]["median_max_ratio"][op] for key, *_ in series for op, _ in ops
                if res[key]["block_bad_frac"].get(op, 0.0) > 0.0)
    ax.axhline(floor, color=VERM, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.annotate("", xy=(5.55, floor), xytext=(5.55, 1.0),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0), zorder=3)
    ax.text(3.0, 6.0, f"gap: every plotted cheat median is at least {floor:.0f}× the radius", fontsize=6.8,
            ha="center", va="center", fontweight="bold",
            bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.5), zorder=3)
    hx = list(range(len(ops)))
    hy = [_honest_max(d, "Qwen3-0.6B", op) for op, _ in ops]
    ax.plot(hx, hy, "o", color=GREEN, ms=6.4, mec=INK, mew=0.7, ls="none", zorder=5)

    handles = [Line2D([], [], marker="o", color=GREEN, mec=INK, mew=0.7, ls="none", ms=6, label="honest (maximum)")]
    handles += [Line2D([], [], marker=mk, color=col, ls="none", ms=5.4, label=lbl)
                for _k, lbl, col, mk in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.762, 0.925), fontsize=6.6,
               frameon=False, handletextpad=0.35, labelspacing=0.75)
    fig.text(0.772, 0.660, "Cheats: median over\nblocks of the largest\nratio.  A cheat is\ndrawn only on the\noperators it breaks.",
             fontsize=6.4, color=MUTED, va="top", linespacing=1.4)

    # (b) five-model calibration
    fig.text(0.012, 0.512, "(b) Honest maximum across five checkpoints (Blackwell GPU)",
             fontsize=8.8, fontweight="bold")
    bx = fig.add_axes((0.215, 0.215, 0.300, 0.255))
    _style_axes(bx)
    models = d.frontier["models"]
    ypos = list(range(len(models)))[::-1]
    for y, m in zip(ypos, models):
        g = m["gemm"]["honest_max_ratio"]
        bx.barh(y + 0.18, g, height=0.32, color=GREEN, zorder=3)
        if g > 0.84:
            bx.text(g - 0.025, y + 0.18, f"{g:.2f}", fontsize=6.2, va="center", ha="right",
                    color="white", fontweight="bold", zorder=5)
        else:
            bx.text(g + 0.025, y + 0.18, f"{g:.2f}", fontsize=6.2, va="center")
        experts = _expert_records(m)
        if experts:
            e = max(v["honest_max_ratio"] for v in experts)
            bx.barh(y - 0.18, e, height=0.32, color="#7fd4b8", zorder=3)
            bx.text(e + 0.025, y - 0.18, f"{e:.2f}", fontsize=6.2, va="center")
    bx.set_yticks(ypos, [m["model"].replace("-Instruct", "") for m in models])
    bx.set_xlim(0, 1.2)
    bx.set_ylim(-0.55, len(models) - 0.45)
    bx.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1.0 = reject"])
    bx.axvline(1.0, color=INK, lw=1.1, zorder=4)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=GREEN, label="linear layers"),
                        Rectangle((0, 0), 1, 1, color="#7fd4b8", label="MoE experts")],
               loc="upper left", bbox_to_anchor=(0.205, 0.168), ncol=2, fontsize=6.4, frameon=False,
               handlelength=1.2, columnspacing=1.2)

    tx = fig.add_axes((0.555, 0.185, 0.435, 0.300))
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(0, 1)
    blocks, bad = frontier_totals(d)
    tx.text(0.0, 0.985, f"{bad} of {blocks:,} honest blocks over the radius", fontsize=7.6,
            fontweight="bold", color=TEXT_ON[GREEN], va="top")
    cols = (0.0, 0.62, 0.83)
    tx.text(cols[0], 0.855, "cheat: caught per drawn unit", fontsize=6.6, color=MUTED, va="center")
    tx.text(cols[1] + 0.07, 0.855, "linear", fontsize=6.6, color=MUTED, va="center", ha="center")
    tx.text(cols[2] + 0.09, 0.855, "router swap", fontsize=6.6, color=MUTED, va="center", ha="center")
    tx.plot([0, 1], [0.805, 0.805], color=INK, lw=0.7)
    for i, m in enumerate(models):
        y = 0.735 - 0.112 * i
        tx.text(cols[0], y, m["model"].replace("-Instruct", ""), fontsize=6.7, va="center")
        tx.text(cols[1] + 0.07, y, f"{100 * m['gemm']['requantised_weight_cheat_detection_rate']:.1f} %",
                fontsize=6.7, va="center", ha="center")
        r = (m.get("moe_router") or {}).get("expert_swap_cheat_detection_rate")
        tx.text(cols[2] + 0.09, y, "no MoE" if r is None else f"{100 * r:.1f} %", fontsize=6.7,
                va="center", ha="center", color=MUTED if r is None else TEXT_ON[VERM],
                fontweight="normal" if r is None else "bold")
    tx.text(0.0, 0.115, "Linear column: requantized weights.  A single swapped\nexpert often sits within "
                        "rounding of the top-k boundary,\nso one draw rarely sees it.",
            fontsize=6.3, color=MUTED, va="top", linespacing=1.4)

    summ = d.c1["summary"]
    fig.add_artist(Line2D([0.012, 0.988], [0.118, 0.118], color=RULE, lw=0.8))
    fig.text(0.012, 0.096, f"(c) End to end in the welded circuit: {summ['attacks_rejected']}/{summ['attacks_total']} "
                           f"dishonest proofs rejected, {summ['honest_passed']}/{summ['honest_total']} honest proofs accepted.",
             fontsize=7.6, fontweight="bold")
    fig.text(0.012, 0.072,
             "(a) and (b) calibrate per-operator certified radii on engine kernels (benchmarks/certified/).\n"
             "The welded circuit in (c) uses its own fixed integer bands; their margins are not yet recorded as distributions.\n"
             "Weight quantization in (a) is simulated by quantize-dequantize in bf16.",
             fontsize=6.4, color=MUTED, va="top", linespacing=1.45)
    return fig


# ---------------------------------------------------------------------------- Figure 5
MODE_STYLE = [
    ("stock_r32", "vLLM baseline", MUTED),
    ("fpn_capture_cudagraph", "+ zero-sync capture", SKY),
    ("fpn_full_online_cpre", "+ full online commitment", BLUE),
    ("live_http_server_cpre", "live HTTP server", GREEN),
]


def fig5(d: Data) -> plt.Figure:
    models = d.throughput_models()
    return _fig5_one(d, models[0]) if len(models) == 1 else _fig5_many(d, models)


def _qwen_conditions(d: Data) -> tuple[int, int, list[float]]:
    tb = d.c2["throughput_bench"]
    return (tb["stock_r32"]["n_reqs"], tb["stock_r32"]["total_gen_tokens"],
            tb["live_http_server_cpre"].get("trials_tok_per_s", []))


def _fig5_one(d: Data, m: dict) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 3.75), facecolor=PAPER)
    ax = fig.add_axes((0.085, 0.260, 0.895, 0.560))
    _style_axes(ax)
    peak = max(m["modes"].values())
    width = 0.19
    present = [(k, lbl, c) for k, lbl, c in MODE_STYLE if k in m["modes"]]
    base = m["modes"]["stock_r32"]
    for i, (key, _lbl, col) in enumerate(present):
        x = (i - (len(present) - 1) / 2) * (width + 0.015)
        v = m["modes"][key]
        ax.bar(x, v, width=width, color=col, zorder=3)
        note = f"{v:,.1f} tok/s" + ("\nbaseline" if key == "stock_r32" else f"\n{100 * v / base:.1f} % kept")
        ax.text(x, v + peak * 0.022, note, ha="center", va="bottom", fontsize=7.4, linespacing=1.35)
    ax.plot([-0.44, 0.44], [0.5 * base, 0.5 * base], color=VERM, lw=1.1, ls=(0, (4, 2)), zorder=4)
    ax.set_xlim(-0.50, 0.50)
    ax.set_ylim(0, peak * 1.22)
    ax.set_xticks([0], [m["model"]])
    ax.set_ylabel("generated tokens per second", fontsize=7.3)
    for y in range(200, int(peak * 1.22), 200):
        ax.axhline(y, color=RULE, lw=0.5, zorder=0)
    handles = [Rectangle((0, 0), 1, 1, color=c, label=lbl) for _k, lbl, c in present]
    handles.append(Line2D([], [], color=VERM, ls=(0, (4, 2)), lw=1.1, label="50 % of baseline (acceptance floor)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.075, 0.925), ncol=3, fontsize=6.9,
               frameon=False, handlelength=1.4, columnspacing=1.5)
    fig.text(0.012, 0.955, "Online serving throughput with proof capture on (vLLM, full CUDA graphs)",
             fontsize=9.0, fontweight="bold")
    nreq, ntok, trials = _qwen_conditions(d)
    foot = (f"{nreq} concurrent requests, {ntok:,} generated tokens, RTX 6000D; prefix cache and continuous batching on.\n"
            f"Baseline and in-process modes: one run each.  Live HTTP: median of {len(trials)} runs "
            f"({', '.join(f'{t:.0f}' for t in trials)} tok/s).\n"
            "The baseline already uses fp32 GEMM accumulation, the numerics that the commitment requires.\n"
            "Phase 1 only (until the receipt is returned).  Proving runs later: Figure 6.")
    fig.text(0.012, 0.145, foot, fontsize=6.4, color=MUTED, va="top", linespacing=1.5)
    return fig


def _fig5_many(d: Data, models: list[dict]) -> plt.Figure:
    """Several models: share of each model's own baseline that every mode keeps."""
    modes = [(k, lbl, c) for k, lbl, c in MODE_STYLE[1:] if any(k in m["modes"] for m in models)]
    row_in = 0.20 * len(modes) + 0.22
    plot_in = row_in * len(models)
    top_in, bottom_in = 0.72, 1.05
    height = plot_in + top_in + bottom_in
    fig = plt.figure(figsize=(7.2, height), facecolor=PAPER)
    ax = fig.add_axes((0.305, bottom_in / height, 0.620, plot_in / height))
    _style_axes(ax)
    bar_h = 0.78 / len(modes)
    labels = []
    for row, m in enumerate(models):
        base = m["modes"]["stock_r32"]
        for j, (key, _lbl, col) in enumerate(modes):
            if key not in m["modes"]:
                continue
            kept = 100 * m["modes"][key] / base
            y = row + (j - (len(modes) - 1) / 2) * bar_h
            ax.barh(y, kept, height=bar_h * 0.9, color=col, zorder=3)
            ax.text(kept + 1.2, y, f"{kept:.1f} %", va="center", fontsize=6.3)
        labels.append(f"{m.get('label', m['model'])}\nbaseline {base:,.0f} tok/s")
    ax.set_yticks(range(len(models)), labels)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_xlim(0, max(112.0, max(100 * v / m["modes"]["stock_r32"] for m in models
                                  for k, v in m["modes"].items() if k != "stock_r32") + 14))
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25 %", "50 %", "75 %", "100 %"])
    ax.axvline(50, color=VERM, lw=1.1, ls=(0, (4, 2)), zorder=4)
    ax.axvline(100, color=MUTED, lw=0.8, zorder=1)
    handles = [Rectangle((0, 0), 1, 1, color=c, label=lbl) for _k, lbl, c in modes]
    handles.append(Line2D([], [], color=VERM, ls=(0, (4, 2)), lw=1.1, label="50 % floor"))
    fig.text(0.012, 1 - 0.16 / height, "Share of each model's own vLLM baseline throughput that is kept",
             fontsize=9.0, fontweight="bold", va="center")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.34 / height), ncol=len(handles),
               fontsize=6.7, frameon=False, handlelength=1.3, columnspacing=1.2)
    nreq, ntok, _trials = _qwen_conditions(d)
    foot = ("vLLM with full CUDA graphs on RTX 6000D.  Each row is measured against its own fp32-accum baseline:\n"
            f"live vLLM benchmark: {nreq} concurrent requests ({ntok:,} gen tokens; HTTP = median of 3 runs); "
            "unified three-model\nbenchmark: 4 waves x 8 requests (64 gen tokens each).  "
            "Phase 1 only: until the receipt is returned.  Proving runs later: Figure 6.")
    fig.text(0.012, 0.52 / height, foot, fontsize=6.4, color=MUTED, va="top", linespacing=1.5)
    return fig


# ---------------------------------------------------------------------------- Figure 6
def fig6(d: Data) -> plt.Figure:
    fig = plt.figure(figsize=(7.2, 4.15), facecolor=PAPER)
    fig.text(0.012, 0.962, "(a) Verification on CPU", fontsize=9.0, fontweight="bold")
    ax = fig.add_axes((0.135, 0.485, 0.315, 0.405))
    _style_axes(ax)
    rows = [("Rust CLI", "rust", BLUE), ("WASM32", "wasm", SKY), ("Python", "python", MUTED)]
    for i, (label, key, col) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = d.verify_range(key)
        ax.barh(y, hi, height=0.52, color=col, zorder=3)
        ax.plot([lo, lo], [y - 0.26, y + 0.26], color="white", lw=1.2, zorder=4)
        text = _fmt_ms(lo, hi) if hi < 1000 else _fmt_s(lo, hi)
        t = ax.text(hi + 70, y, text, va="center", fontsize=7.0, zorder=5)
        t.set_bbox(dict(facecolor=PAPER, edgecolor="none", pad=0.6))
    gate = d.c2["verifier_gate_ms"]
    ax.axvline(gate, color=VERM, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.text(gate - 60, 2.47, "3 s budget", fontsize=6.5, color=TEXT_ON[VERM], ha="right", va="center")
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.set_xlim(0, 3200)
    ax.set_ylim(-0.45, 2.7)
    ax.set_xticks([0, 1000, 2000, 3000], ["0", "1 s", "2 s", "3 s"])
    fig.text(0.012, 0.410, f"{len(d.honest_proofs())} honest proofs: bar = slowest, white tick = fastest.  WASM32 runs in wasmtime.",
             fontsize=6.4, color=MUTED)

    # wire footprint table
    summ = d.c2["summary"]
    s1 = d.c2["live_api_scenarios"]["S1_concurrent_and_prefix_cache"]["requests"][0]
    s2 = d.c2["live_api_scenarios"]["S2_hidden_think_cot_stripped"]
    wire = [("Online receipt", f"{summ['max_online_receipt_bytes']:,} B"),
            ("Response extension, stateless", f"{s1['wire_extension_bytes']:,} B"),
            ("state_blob (optional, constant)", f"{summ['constant_state_blob_bytes']:,} B"),
            ("  same, base64 on the wire", f"{s2['state_blob_wire_b64_bytes']:,} B"),
            ("Proof, fetched later", f"{s1['proof_bytes']:,} B"),
            ("Unified circuit descriptor, once", f"{d.unified['desc_bytes']:,} B")]
    fig.text(0.012, 0.345, "What crosses the network", fontsize=7.8, fontweight="bold")
    fig.add_artist(Line2D([0.012, 0.450], [0.320, 0.320], color=INK, lw=0.7))
    for i, (k, v) in enumerate(wire):
        y = 0.285 - 0.047 * i
        fig.text(0.012, y, k, fontsize=6.9, va="center")
        fig.text(0.450, y, v, fontsize=6.9, va="center", ha="right")

    # (b) prover cost
    fig.text(0.510, 0.962, "(b) Commitment and proving cost", fontsize=9.0, fontweight="bold")
    breakdown = d.stage_breakdown()
    bx = fig.add_axes((0.700, 0.315, 0.250, 0.575))
    _style_axes(bx)
    if breakdown is None:
        fams = d.unified_families()
        live = [r["prove_s"] for r in d.c2_requests()]
        bars = [("Commit checkpoint, once", None, None)]
        bars += [(f["model"], f["commit_s"], GREEN) for f in fams]
        bars += [("Offline trace build", None, None)]
        bars += [(f["model"], f["trace_build_s"], BLUE) for f in fams]
        bars += [("Prove stage, per request", None, None)]
        bars += [(f["model"], f["prove_s"], ORANGE) for f in fams]
        bars += [(f"{d.c2['model']}, live HTTP (max)", max(live), ORANGE)]
        bx.set_xscale("log")
        bx.set_xlim(5, 5000)
        ticks, labels = [], []
        for i, (label, val, col) in enumerate(bars):
            y = len(bars) - 1 - i
            ticks.append(y)
            labels.append(label)
            if val is not None:
                bx.barh(y, val, height=0.66, color=col, zorder=3)
                bx.text(val * 1.12, y, f"{val:.0f} s", va="center", fontsize=6.4)
        bx.set_ylim(-0.6, len(bars) - 0.4)
        bx.set_yticks(ticks, labels)
        for tl, (_l, val, _c) in zip(bx.get_yticklabels(), bars):
            if val is None:
                tl.set_fontweight("bold")
            tl.set_fontsize(6.4)
        bx.tick_params(axis="y", length=0)
        bx.set_xticks([10, 100, 1000], ["10", "100", "1,000 s"])
        bx.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        short = {"Qwen3-30B-A3B-FP8": "Qwen3-30B-FP8"}
        cols = (0.700, 0.835, 0.975)
        mem = [("", *[short.get(f["model"], f["model"]) for f in fams]),
               ("Peak host RSS", *[f"{f['peak_rss_gib']:.1f} GiB" for f in fams]),
               ("Peak prover VRAM", *[f"{f['prover_vram_peak_gib']:.1f} GiB" for f in fams])]
        for i, (k, *vals) in enumerate(mem):
            y = 0.205 - 0.047 * i
            weight = "bold" if i == 0 else "normal"
            fig.text(0.510, y, k, fontsize=6.6, va="center")
            for x, v in zip(cols, vals):
                fig.text(x, y, v, fontsize=6.4 if i == 0 else 6.6, va="center", ha="right", fontweight=weight)
        env = d.c1["envelope"]
        fig.text(0.510, 0.045,
                 "Unified-circuit runs (one circuit_root), one proof each, RTX 6000D,\n"
                 f"draw budget {env['m_attn']} + {env['m_mlp']} + {env['m_gen']}.  Prove = proof stage only; the "
                 "offline trace\nbuild is timed separately.  Live HTTP: "
                 f"{len(live)} {d.c2['model']} requests.",
                 fontsize=6.0, color=MUTED, va="center", linespacing=1.35)
    else:
        source, stages = breakdown
        items = sorted(stages.items(), key=lambda kv: -kv[1])
        total = sum(stages.values())
        ys = list(range(len(items)))[::-1]
        for y, (name, val) in zip(ys, items):
            bx.barh(y, val, height=0.62, color=ORANGE, zorder=3)
            bx.text(val + total * 0.01, y, f"{val:.1f} s ({100 * val / total:.0f} %)", va="center", fontsize=6.4)
        bx.set_yticks(ys, [n.replace("_", " ") for n, _ in items])
        bx.set_xlim(0, max(stages.values()) * 1.55)
        bx.set_xlabel("seconds", fontsize=6.8)
        fig.text(0.510, 0.12, f"Stage breakdown from {source}; total {total:.1f} s.", fontsize=6.4,
                 color=MUTED)
    return fig


# ---------------------------------------------------------------------------- numbers for the paper
def _tex_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def measurement_macros(d: Data) -> str:
    """LaTeX macros so that paper/main.tex quotes the same receipts as the figures."""
    tb = d.c2["throughput_bench"]
    summ = d.c2["summary"]
    base = tb["stock_r32"]["gen_tok_per_s"]
    runs = {r["case"]: r for r in d.c1["honest_runs"]}
    small, big = runs["Qwen3-0.6B-bf16-eos"], runs["Qwen3-4B-bf16-eos-skdown3"]
    com = d.c1["model_commitments"]
    live = d.c2_requests()
    env = d.c1["envelope"]
    per_req = tb["stock_r32"]["elapsed_s"] / tb["stock_r32"]["n_reqs"]
    ratio_lo = min(r["prove_s"] for r in live) / per_req
    ratio_hi = max(r["prove_s"] for r in live) / per_req
    blocks, bad = frontier_totals(d)
    res = d.cheats["results"]
    floor = min(res[k]["median_max_ratio"][op]
                for k in ("subst", "int4", "fp8w", "skipA", "skipB", "kv_trunc")
                for op in ("QKV", "ATT", "OPROJ", "GU", "DOWN", "N1", "N2")
                if res[k]["block_bad_frac"].get(op, 0.0) > 0.0)
    lean = sorted((ROOT / "lean" / "FlashProveNext").glob("*.lean"))
    audits = sum(1 for p in lean for ln in p.read_text(encoding="utf-8").split("\n")
                 if ln.startswith("#print axioms"))
    values = {
        "TpStock": f"{base:.1f}",
        "TpCapture": f"{tb['fpn_capture_cudagraph']['gen_tok_per_s']:.1f}",
        "TpFull": f"{tb['fpn_full_online_cpre']['gen_tok_per_s']:.1f}",
        "TpHttp": f"{tb['live_http_server_cpre']['gen_tok_per_s']:.1f}",
        "KeptCapture": f"{summ['capture_only_retention_pct']:.1f}",
        "KeptFull": f"{summ['full_online_cpre_retention_pct']:.1f}",
        "KeptHttp": f"{summ['live_http_server_cpre_retention_pct']:.1f}",
        "NReqs": str(tb["stock_r32"]["n_reqs"]),
        "NGenTokens": _tex_int(tb["stock_r32"]["total_gen_tokens"]),
        "VerifyRust": "{:.0f}--{:.0f}".format(*d.verify_range("rust")),
        "VerifyWasm": "{:.0f}--{:.0f}".format(*d.verify_range("wasm")),
        "VerifyPython": "{:.2f}--{:.2f}".format(*(v / 1000 for v in d.verify_range("python"))),
        "NHonest": str(len(d.honest_proofs())),
        "NHonestOffline": str(d.c1["summary"]["honest_passed"]),
        "NAttacks": str(d.c1["summary"]["attacks_total"]),
        "NRejected": str(d.c1["summary"]["attacks_rejected"]),
        "ProofBytes": _tex_int(big["proof_bytes"]),
        "ReceiptBytes": str(summ["max_online_receipt_bytes"]),
        "WireBytes": str(live[0]["wire_extension_bytes"]),
        "StateBytes": _tex_int(summ["constant_state_blob_bytes"]),
        "CommitSmall": f"{com['Qwen3-0.6B']['commit_time_s']:.0f}",
        "CommitBig": f"{com['Qwen3-4B']['commit_time_s']:.0f}",
        "ScalarsSmall": _tex_int(com["Qwen3-0.6B"]["value_verified_scalars"]),
        "ScalarsBig": _tex_int(com["Qwen3-4B"]["value_verified_scalars"]),
        "TraceSmall": f"{small['trace_commit_s']:.2f}",
        "TraceBig": f"{big['trace_commit_s']:.2f}",
        "ProveSmall": f"{small['prove_s']:.0f}",
        "ProveBig": f"{big['prove_s']:.0f}",
        "RssSmall": f"{small['peak_rss_gib']:.1f}",
        "RssBig": f"{big['peak_rss_gib']:.1f}",
        "VramSmall": f"{small['peak_vram_gib']:.1f}",
        "VramBig": f"{big['peak_vram_gib']:.1f}",
        "ProveLiveLo": f"{min(r['prove_s'] for r in live):.0f}",
        "ProveLiveHi": f"{max(r['prove_s'] for r in live):.0f}",
        "NLive": str(len(live)),
        "ServePerReq": f"{per_req:.2f}",
        "CostRatio": f"{int(round(ratio_lo))}--{int(round(ratio_hi))}",
        "DrawsAttn": str(env["m_attn"]),
        "DrawsMlp": str(env["m_mlp"]),
        "DrawsGen": str(env["m_gen"]),
        "Queries": str(env["queries"]),
        "CalBlocks": _tex_int(blocks),
        "CalBad": str(bad),
        "GapFloor": f"{floor:.0f}",
        "LeanModules": str(len(lean)),
        "LeanAudits": str(audits),
    }
    # Unified-circuit receipt (one circuit_root across dense and MoE families).
    fams = d.unified_families()
    uni_verify = {k: [f["verify"][f"{k}_ms"] for f in fams] for k in ("rust", "wasm", "python")}
    moe = _moe_rejections(d)
    values.update({
        "NUnified": str(len(fams)),
        "UniDescBytes": _tex_int(d.unified["desc_bytes"]),
        "UniRootShort": d.unified["unified_circuit_root"][:8],
        "UniContainerMiB": f"{fams[0]['container_bytes'] / 2**20:g}",
        "UniVerifyRust": "{:.0f}--{:.0f}".format(min(uni_verify["rust"]), max(uni_verify["rust"])),
        "UniVerifyWasm": "{:.0f}--{:.0f}".format(min(uni_verify["wasm"]), max(uni_verify["wasm"])),
        "UniVerifyPython": "{:.2f}--{:.2f}".format(min(uni_verify["python"]) / 1000, max(uni_verify["python"]) / 1000),
        "UniMoeRejected": str(moe["all"][0]),
        "UniMoeTotal": str(moe["all"][1]),
        "UniTopkRejected": str(moe["topk"][0]),
        "UniTopkTotal": str(moe["topk"][1]),
    })
    tags = {"Qwen3-4B": "QwenDense", "gpt-oss-20b": "GptOss", "Qwen3-30B-A3B-FP8": "QwenMoe"}
    for f in fams:
        tag = tags.get(f["model"])
        if tag is None:
            continue
        values.update({
            f"Commit{tag}": f"{f['commit_s']:.0f}",
            f"Trace{tag}": f"{f['trace_build_s']:.1f}",
            f"Prove{tag}": f"{f['prove_s']:.0f}",
            f"Rss{tag}": f"{f['peak_rss_gib']:.1f}",
            f"Vram{tag}": f"{f['prover_vram_peak_gib']:.1f}",
            f"Kept{tag}": f"{100 * f['online_cpre_tok_per_s'] / f['stock_tok_per_s']:.1f}",
        })
    head = ("% Generated by paper/figures/gen_all_figures.py from the receipts in benchmarks/.\n"
            "% Do not edit by hand.\n")
    return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())


# ---------------------------------------------------------------------------- driver
FIGURES = [
    ("fig1_system_protocol", fig1),
    ("fig2_welded_circuit", fig2),
    ("fig3_zk_boundary", fig3),
    ("fig4_error_separation", fig4),
    ("fig5_vllm_throughput", fig5),
    ("fig6_verify_and_proof", fig6),
]


def render(out_dir: Path, preview_dir: Path | None) -> list[str]:
    data = Data()
    names = []
    for name, build in FIGURES:
        obj = build(data)
        if isinstance(obj, Canvas):
            fig, boxed = obj.fig, obj.boxed
        else:
            fig, boxed = obj, ()
        check_layout(fig, name, boxed)
        fig.savefig(out_dir / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None},
                    facecolor=PAPER)
        fig.savefig(out_dir / f"{name}.svg", metadata={"Date": None, "Creator": None}, facecolor=PAPER)
        if preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_dir / f"{name}.png", dpi=220, facecolor=PAPER)
        plt.close(fig)
        names.append(name)
        print(f"ok  {name}")
    (out_dir / "measurements.tex").write_text(measurement_macros(data), encoding="utf-8")
    for _, blob_list in (("c3", data.c3), ("c4", data.c4)):
        for path, _blob in blob_list:
            print(f"    read optional receipt {path.relative_to(ROOT)}")
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--preview-dir", type=Path, help="also write PNG previews here (not for commit)")
    ap.add_argument("--check", action="store_true",
                    help="render to a temporary directory and compare SVGs with the checked-in files")
    args = ap.parse_args(argv)
    if args.check:
        with tempfile.TemporaryDirectory() as td:
            names = render(Path(td), None)
            stale = [n for n in names
                     for target in (FIG_DIR, DOC_FIG_DIR)
                     if not (target / f"{n}.svg").exists()
                     or not filecmp.cmp(Path(td) / f"{n}.svg", target / f"{n}.svg", shallow=False)]
            tex = FIG_DIR / "measurements.tex"
            if not tex.exists() or not filecmp.cmp(Path(td) / "measurements.tex", tex, shallow=False):
                stale.append("measurements.tex")
        if stale:
            print("stale figures (re-run gen_all_figures.py): " + ", ".join(sorted(set(stale))), file=sys.stderr)
            return 1
        print("figures are current")
        return 0
    names = render(FIG_DIR, args.preview_dir)
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(FIG_DIR / f"{n}.svg", DOC_FIG_DIR / f"{n}.svg")
    print(f"wrote {len(names)} PDF + SVG figures to paper/figures/ and SVG copies to docs/figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
