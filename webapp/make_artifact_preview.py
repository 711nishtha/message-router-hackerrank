#!/usr/bin/env python3
"""Stitch hf/index.html + hf/styles.css + hf/app.js + hf/data.json into ONE
self-contained HTML file (webapp/artifact_preview.html) for environments that
need a single file with no sibling-file fetches (e.g. the Artifact preview
tool). The deployed HF Space keeps the four files separate; this build exists
purely for previewing the same app outside of hf/.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = HERE.parent / "hf"

html = (HF / "index.html").read_text(encoding="utf-8")
css = (HF / "styles.css").read_text(encoding="utf-8")
js = (HF / "app.js").read_text(encoding="utf-8")
data = (HF / "data.json").read_text(encoding="utf-8")

html = html.replace('<link rel="stylesheet" href="styles.css" />', f"<style>\n{css}\n</style>")
html = html.replace(
    '<script src="app.js"></script>',
    f'<script type="application/json" id="app-data">{data}</script>\n<script>\n{js}\n</script>',
)

out = HERE / "artifact_preview.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
