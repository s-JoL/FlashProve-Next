# Paper (`paper/`)

**[`main.pdf`](main.pdf)**: *FlashProve-Next: Verifiable Inference for Production LLM APIs*.

| File | Contents |
|---|---|
| [`main.tex`](main.tex) | LaTeX source |
| [`references.bib`](references.bib) | bibliography |
| [`figures/gen_all_figures.py`](figures/gen_all_figures.py) | draws the six figures and writes `figures/measurements.tex` |
| `figures/measurements.tex` | LaTeX macros for the measured numbers in the text (generated) |
| `figures/fig*.pdf`, `figures/fig*.svg` | the figures; the SVG files are copied to [`docs/figures/`](../docs/figures) |

## Rebuild

You need Python 3.10 or later with Matplotlib, and
[`tectonic`](https://tectonic-typesetting.github.io/).

```bash
pip install matplotlib
python3 paper/figures/gen_all_figures.py     # reads the JSON receipts under benchmarks/
tectonic paper/main.tex                      # writes paper/main.pdf
```

`gen_all_figures.py --check` fails if a figure or a macro no longer matches the receipts. The
script also fails if any label leaves its box, leaves the page or overlaps another label. The
exact SVG bytes depend on the Matplotlib version; the checked-in files were drawn with
Matplotlib 3.11.

When further receipts named `benchmarks/**/c3_*.json` (more models) or `benchmarks/**/c4_*.json`
(a `prover_stage_breakdown_s` mapping) are present, the same command adds them to Figures 5
and 6. The tables and prose in `main.tex` are written by hand and need review when results change.
