"""Write the ranked results as CSV plus a one-page HTML triage report."""

import base64
import html
import io
import os
import urllib.parse

import numpy as np
import pandas as pd


def _thumb(cutout):
    """Small PNG of the difference cutout, base64-encoded (needs matplotlib)."""
    if cutout is None:
        return ""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from astropy.io import fits

        with fits.open(io.BytesIO(bytes(cutout)), ignore_missing_simple=True) as h:
            img = np.asarray(h[0].data, float)
        img = np.nan_to_num(img)
        lo, hi = np.percentile(img, [5, 99.7])
        fig = plt.figure(figsize=(1.3, 1.3), dpi=80)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.arcsinh((img - lo) / max(hi - lo, 1e-9) * 10), origin="lower", cmap="gray")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" width="104">'
    except Exception:
        return ""


def _links(desig):
    if not isinstance(desig, str) or not desig:
        return ""
    q = urllib.parse.quote(desig)
    return (f'<a href="https://minorplanetcenter.net/db_search/show_object?object_id={q}">MPC</a> · '
            f'<a href="https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={q}">JPL</a> · '
            f'<a href="https://lsst.fink-portal.org/{q.replace("%20", "_")}">Fink</a>')


def write_report(results: pd.DataFrame, outdir: str, title: str, cutouts: pd.Series = None, top: int = 200):
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "oddrocks_ranked.csv")
    results.to_csv(csv_path)
    hits = results[results["score"] > 0].head(top)

    show = [c for c in ["mjd", "band", "mag", "a", "e", "i", "q", "T_J", "minor_axis_ratio", "mag_excess",
                        "coma_frac", "tail_sigma", "spin_period_h", "amplitude", "recent_excess", "n_det"]
            if c in hits.columns]
    rows = []
    for idx, r in hits.iterrows():
        desig = r.get("designation", idx)
        desig = idx if (desig is None or (isinstance(desig, float) and np.isnan(desig))) else desig
        thumb = _thumb(cutouts.get(idx)) if cutouts is not None else ""
        nums = " ".join(f"<span><b>{c}</b> {r[c]:.5f}</span>" if c == "mjd" and isinstance(r[c], (float, np.floating)) and np.isfinite(r[c])
                        else f"<span><b>{c}</b> {r[c]:.3g}</span>" if isinstance(r[c], (float, np.floating)) and np.isfinite(r[c])
                        else (f"<span><b>{c}</b> {html.escape(str(r[c]))}</span>" if isinstance(r[c], str) else "")
                        for c in show)
        rows.append(f"""<tr><td class="s">{r['score']:.1f}</td><td>{thumb}</td>
<td><div class="d">{html.escape(str(desig))}</div><div class="l">{_links(str(desig))}</div></td>
<td><div class="t">{html.escape(r['tags'])}</div><div class="w">{html.escape(r['why'])}</div><div class="n">{nums}</div></td></tr>""")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;color:#1b1f24}}h1{{font-size:20px}}
table{{border-collapse:collapse;width:100%}}td{{border-top:1px solid #ddd;padding:8px;vertical-align:top}}
.s{{font-size:22px;font-weight:700;width:48px}}.d{{font-weight:600}}.l,.n{{font-size:12px;color:#555}}
.t{{font-family:monospace;color:#7a3e00}}.w{{margin:4px 0}}.n span{{margin-right:10px}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>{len(results)} scored, {int((results['score'] > 0).sum())} flagged. Scores run 0-10; anything 8+ deserves a human look
the same day. Every flag is a candidate, not a discovery: check the cutout, then the object's MPC page for known activity.</p>
<table>{''.join(rows) or '<tr><td>No candidates this run.</td></tr>'}</table></body></html>"""
    html_path = os.path.join(outdir, "oddrocks_report.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return csv_path, html_path
