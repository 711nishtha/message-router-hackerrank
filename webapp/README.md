# webapp/ — build tooling for the hf/ demo

The actual interactive site (what you'd deploy or open in a browser) lives in
[`../hf/`](../hf/). This folder is just the two scripts that produce it and a
preview build for sharing outside `hf/`:

| File | Purpose |
|---|---|
| `build_data.py` | Joins `../dataset/*.csv` + `../runs/decisions.json` (+ `../cache/media_cache.json` if present) into `../hf/data.json`. Run it after any change to the pipeline's output. |
| `make_artifact_preview.py` | Inlines `../hf/{index.html,styles.css,app.js,data.json}` into one self-contained `artifact_preview.html` (this folder) — useful for sharing a live preview link without deploying. |
| `artifact_preview.html` | Generated output of the above. Not needed for HF deployment — that's `../hf/` as-is. |

```bash
python webapp/build_data.py            # regenerate hf/data.json
python webapp/make_artifact_preview.py # regenerate webapp/artifact_preview.html
```
