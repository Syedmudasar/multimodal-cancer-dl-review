"""Report the printed size of the smallest text in every figure.

The manuscript is typeset with a 468 pt text width; WIDTHS gives the fraction of the text width
at which each figure is included (\\includegraphics[width=...\\linewidth]). Text below 7 pt is
listed (maths sub- and superscripts are normally about 70% of the surrounding text).
Requires: pip install pymupdf
"""
import os, sys
import pymupdf

TEXTWIDTH = 468.0
WIDTHS = {"fig_flow": 1.0, "fig_sources": 0.84, "fig_datasets": 1.0, "fig2_overview": 1.0,
          "fig3_architectures": 1.0, "fig_foundation_models": 0.91, "fig4_hexafuse": 1.0,
          "fig_tasks": 0.69, "fig_task_family": 0.83, "fig_arch_pie": 0.89, "fig_arch_year": 0.92,
          "fig_modality_family": 0.84, "fig_landmark_repro": 0.98, "fig_challenges": 1.0}
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "output")
for name, frac in WIDTHS.items():
    page = pymupdf.open(os.path.join(out, name + ".pdf"))[0]
    scale = TEXTWIDTH * frac / page.rect.width
    spans = [(round(s["size"] * scale, 1), s["text"].strip()) for b in page.get_text("dict")["blocks"]
             for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
    small = [t for t in spans if t[0] < 7 and sum(c.isalpha() for c in t[1]) > 3]
    print(f"{name:24s} smallest {min(spans)[0]:4} pt   words below 7 pt: {small[:4] or 'none'}")
