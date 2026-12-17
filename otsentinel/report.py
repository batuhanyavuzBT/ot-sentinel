"""Grafikler ve tek dosyalık HTML güvenlik panosu."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .assets import ASSETS, TAGS
from .attacks import DT
from .sentinel import ENSEMBLE

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, ATTACK = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ec4647"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 140, "savefig.bbox": "tight", "lines.linewidth": 1.4, "axes.axisbelow": True,
})


def _shade(ax, scenarios, label=False):
    for s in scenarios:
        ax.axvspan(s.start_s / 3600, (s.start_s + s.duration_s) / 3600, color=ATTACK, alpha=0.18, lw=0)
        if label:
            ax.text((s.start_s + s.duration_s / 2) / 3600, 1.03, s.sid[1:], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=INK2)


def _day_ticks(ax, n_rows):
    days = int(n_rows * DT / 86_400)
    ax.set_xticks([24 * d for d in range(days + 1)])
    ax.set_xticklabels([f"{d + 1}. gün" for d in range(days)] + [""])


def fig_process(r, out):
    tags = ["BS1_TipTemp", "BS1_WeldForce", "PO1_ExhaustTemp", "AS1_Torque", "UT_AirPressure", "NET_PO1_PktRate"]
    test, h = r["test"], np.arange(len(r["test"])) * DT / 3600
    fig, axes = plt.subplots(len(tags), 1, figsize=(8, 8.6), sharex=True)
    for ax, c in zip(axes, tags):
        ax.plot(h[::3], test[c].to_numpy()[::3], color=COLORS[0], lw=0.6)
        if c.startswith("NET"): ax.set_yscale("log")
        _shade(ax, r["scenarios"], label=ax is axes[0])
        ax.set_ylabel(f"{c}\n({TAGS[c].unit})", fontsize=8)
    axes[0].set_title("Test haftası: seçili sinyaller (kırmızı bant = saldırı, numara = senaryo)", pad=16)
    _day_ticks(axes[-1], len(test))
    fig.savefig(out / "fig1_proses_sinyalleri.png"); plt.close(fig)


def fig_scores(r, out):
    names = list(r["scores"])
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 1.5 * len(names)), sharex=True)
    for ax, n, col in zip(axes, names, COLORS):
        s = r["scores"][n] / r["thr"][n]
        h = np.arange(len(s)) * DT / 3600
        ax.plot(h[::2], s[::2], color=col, lw=0.7)
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_yscale("symlog", linthresh=2.0) if n == ENSEMBLE else ax.set_yscale("log")
        ax.set_ylabel("skor / eşik", fontsize=8)
        ax.set_title(n, fontsize=9, pad=14 if ax is axes[0] else 3)
        _shade(ax, r["scenarios"], label=ax is axes[0])
    _day_ticks(axes[-1], len(s))
    axes[-1].set_xlabel("kesikli çizgi = alarm eşiği")
    fig.tight_layout(); fig.savefig(out / "fig2_anomali_skorlari.png"); plt.close(fig)


def fig_roc_pr(r, out):
    y, m = r["test"]["attack"].to_numpy(), r["mask"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.7))
    for (n, s), col in zip(r["scores"].items(), COLORS):
        fpr, tpr, _ = roc_curve(y[m], s[m]); pr, rc, _ = precision_recall_curve(y[m], s[m])
        a1.plot(fpr, tpr, color=col, label=n, lw=1.8); a2.plot(rc, pr, color=col, label=n, lw=1.8)
    a1.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":")
    a1.set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC eğrisi")
    a2.set(xlabel="Duyarlılık (recall)", ylabel="Kesinlik (precision)", title="Precision–Recall eğrisi")
    a1.legend(frameon=False, loc="lower right", fontsize=7.5)
    fig.savefig(out / "fig3_roc_pr.png"); plt.close(fig)


def fig_heatmap(r, out):
    D = pd.DataFrame(r["delays"]).T
    D.columns = [s.sid for s in r["scenarios"]]
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#0e3d7e", "#cce3fd"])
    cmap.set_bad("#efefef")
    V = np.log10(D.to_numpy() + 5)
    vmax = np.nanmax(V) if np.isfinite(V).any() else 1
    ax.imshow(np.ma.masked_invalid(V), cmap=cmap, aspect="auto", vmin=np.log10(5), vmax=vmax)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            v = D.iat[i, j]
            dark = not np.isnan(v) and np.log10(v + 5) < (np.log10(5) + vmax) / 2
            ax.text(j, i, "kaçtı" if np.isnan(v) else (f"{v:.0f} sn" if v < 600 else f"{v/60:.0f} dk"),
                    ha="center", va="center", fontsize=7.5, color=INK2 if np.isnan(v) else ("#ffffff" if dark else INK))
    ax.set_xticks(range(D.shape[1]), [f"{s.sid}\n{s.technique}" for s in r["scenarios"]], fontsize=8)
    ax.set_yticks(range(D.shape[0]), D.index)
    ax.grid(False); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, D.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, D.shape[0]), minor=True)
    ax.grid(which="minor", color="#ffffff", lw=2); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("Senaryo bazında tespit gecikmesi (koyu = hızlı tespit)")
    fig.savefig(out / "fig4_tespit_gecikmesi.png"); plt.close(fig)


def fig_ablation(res_inv, res_raw, out):
    models = [m for m in res_inv["model"] if m in set(res_raw["model"])]
    a, b = res_raw.set_index("model").loc[models], res_inv.set_index("model").loc[models]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    yy = np.arange(len(models))
    for ax, metric, title, fmt in zip(axes, ["f1", "attacks_detected"], ["F1 skoru", "Yakalanan senaryo sayısı"],
                                      ["{:.2f}", "{:.0f}"]):
        ax.barh(yy - 0.19, a[metric], 0.34, color=COLORS[0], label="Yalnız pencere öznitelikleri")
        ax.barh(yy + 0.19, b[metric], 0.34, color=COLORS[1], label="+ proses değişmezleri")
        top = max(a[metric].max(), b[metric].max(), 1e-9)
        for k in range(len(models)):
            ax.text(a[metric].iloc[k] + top * 0.015, k - 0.19, fmt.format(a[metric].iloc[k]), va="center", fontsize=7.5, color=INK2)
            ax.text(b[metric].iloc[k] + top * 0.015, k + 0.19, fmt.format(b[metric].iloc[k]), va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(yy, models); ax.set_xlim(0, top * 1.12); ax.set_title(title)
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.0, -0.32), ncol=2)
    fig.savefig(out / "fig5_ablasyon.png"); plt.close(fig)


def fig_case(r, out, kind="weld_calib", tag="BS1_TipTemp"):
    """Vaka: değerler normal aralıkta kalırken ilişki kalıntısının saldırıyı açığa çıkarması."""
    s = next(x for x in r["scenarios"] if x.kind == kind)
    a, b = s.i0 - 1800 // DT, s.i1 + 1200 // DT
    t = (np.arange(a, b) - s.i0) * DT / 60
    test, sen = r["test"], r["sentinel"]
    val = test[tag].rolling(12, min_periods=1).mean().to_numpy()[a:b]
    z = r["X"][a:b, sen.features.index(f"{tag}|inv")]
    lo, hi = r["train"][tag][r["train"]["MES_Running"] == 1].quantile([0.005, 0.995])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True)
    a1.axhspan(lo, hi, color=COLORS[0], alpha=0.10, lw=0)
    a1.plot(t, val, color=COLORS[0])
    a1.text(t[0], hi, " normal üretim aralığı (%99)", va="bottom", fontsize=7.5, color=INK2)
    a1.set_ylabel(f"{tag} ({TAGS[tag].unit})"); a1.set_title(f"{s.sid} — {s.title}")
    a2.plot(t, z, color=COLORS[1]); a2.axhline(0, color=AXIS, lw=0.8)
    a2.set_ylabel("ilişki kalıntısı (σ)"); a2.set_xlabel("saldırı başlangıcına göre zaman (dk)")
    for ax in (a1, a2):
        ax.axvspan(0, s.duration_s / 60, color=ATTACK, alpha=0.18, lw=0)
    fig.savefig(out / "fig6_vaka_gizli_saldiri.png"); plt.close(fig)


def fig_benchmark(per_seed: pd.DataFrame, out):
    g = per_seed.groupby("model", sort=False)
    models = list(g.groups)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.1), sharey=True)
    yy = np.arange(len(models))
    for ax, metric, title in zip(axes, ["f1", "attacks_detected", "false_alarms_per_day"],
                                 ["F1 skoru", "Yakalanan senaryo (/11)", "Yanlış alarm / gün"]):
        mu, sd = g[metric].mean(), g[metric].std().fillna(0)
        ax.barh(yy, mu, 0.6, color=COLORS[0], xerr=sd, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for k, m in enumerate(models):
            ax.text(mu[m] + sd[m] + mu.max() * 0.03, k, f"{mu[m]:.2f}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(yy, models); ax.set_title(title); ax.set_xlim(0, (mu + sd).max() * 1.2 + 1e-9)
        ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.suptitle(f"{per_seed['seed'].nunique()} bağımsız tohum: ortalama ± standart sapma", x=0.01, ha="left",
                 fontsize=9, color=INK2, y=1.02)
    fig.savefig(out / "fig7_kiyaslama.png"); plt.close(fig)


# ------------------------------------------------------------------ HTML pano
_CSS = """
:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--accent:#257de0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0}h2{font-size:16px;margin:34px 0 10px}
.sub{color:var(--ink2);margin:4px 0 22px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.kpi b{display:block;font-size:26px;font-weight:650}
.kpi span{color:var(--ink2);font-size:12.5px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 14px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}th{text-align:left;color:var(--ink2);font-weight:600;padding:8px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:8px;border-bottom:1px solid var(--line);vertical-align:top}tr:last-child td{border-bottom:0}.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:1px 9px;border-radius:99px;font-size:12px;font-weight:600;border:1px solid}
.s3{color:#a51d1e;border-color:#dc3c3d;background:#fdeeee}.s2{color:#9a4a16;border-color:#f18a59;background:#fef1ea}
.s1{color:#7a5600;border-color:#fbb315;background:#fff7e0}.s0{color:#555;border-color:#c2c2c2;background:#f3f3f3}
.ok{color:#006c10;font-weight:600}.no{color:#a51d1e;font-weight:600}code{font-size:12px;background:#f3f3f3;padding:1px 5px;border-radius:4px}
img{max-width:100%;display:block;margin:8px auto}.muted{color:var(--ink2);font-size:12.5px}
"""
_SEV = {"Düşük": "s0", "Orta": "s1", "Yüksek": "s2", "Kritik": "s3"}
_ICON = {"Düşük": "○", "Orta": "◔", "Yüksek": "◑", "Kritik": "●"}


def _img(path: Path) -> str:
    return f'<img alt="{path.stem}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


def _table(headers, rows) -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(c if c.startswith("<td") else f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="card"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def _num(v, fmt="{:.2f}"):
    return f'<td class="num">{"–" if pd.isna(v) else fmt.format(v)}</td>'


def write_html(r, out: Path, figs: list[str]) -> Path:
    e, s, m = html.escape, r["summary"], r["matches"]
    yn = lambda ok: f'<span class="{"ok" if ok else "no"}">{"✓ evet" if ok else "✗ hayır"}</span>'
    sev = lambda x: f'<span class="pill {_SEV[x]}">{_ICON[x]} {x}</span>' if x else "–"
    kpis = [
        (f"{s['senaryo_yakalanan']}/{s['senaryo_toplam']}", "saldırı senaryosu yakalandı"),
        (f"{s['medyan_gecikme_s']:.0f} sn", "medyan tespit gecikmesi"),
        (f"{s['yanlis_olay']}", f"yanlış olay ({len(r['test']) * DT / 86_400:.0f} günde)"),
        (f"{s['dogru_varlik']}/{s['senaryo_toplam']}", "doğru varlığa atfedilen"),
        (f"{s['dogru_teknik']}/{s['senaryo_toplam']}", "doğru ATT&CK tekniği önerilen"),
    ]
    sc_rows = [[e(x.senaryo), f"<code>{x.teknik}</code>", e(x.hedef), e(x.baslik), yn(x.yakalandi),
                _num(x.gecikme_s, "{:.0f} sn"), sev(x.onem), yn(x.dogru_varlik), yn(x.dogru_teknik)]
               for x in m.itertuples()]
    inc_rows = []
    for i in r["incidents"]:
        feats = "<br>".join(f"<code>{e(f['feature'])}</code> {e(f['desc'])} <span class='muted'>(|z|={f['z']})</span>"
                            for f in i["top_features"][:3])
        tech = "<br>".join(f"<code>{t['id']}</code> {e(t['name'])}" for t in i["techniques"]) or "–"
        inc_rows.append([i["id"], e(i["start"][:16].replace("T", " ")), _num(i["duration_min"], "{:.0f} dk"),
                         sev(i["severity"]), f"<b>{e(i['asset'])}</b><br><span class='muted'>{e(i['zone'])} · {i['asset_ip']}</span>",
                         feats, tech, e(i["true_scenario"] or "yanlış alarm")])
    mod_rows = [[e(x.model), _num(x.precision), _num(x.recall), _num(x.f1), _num(x.roc_auc), _num(x.pr_auc),
                 f'<td class="num">{x.attacks_detected}/{x.n_attacks}</td>', _num(x.mean_delay_s, "{:.0f} sn"),
                 _num(x.false_alarms_per_day, "{:.1f}")] for x in r["results"].itertuples()]
    inv = r["sentinel"].fb.miner.table
    inv_rows = [[f"<code>{e(x.hedef)}</code>", e(TAGS[x.hedef].desc), _num(x.R2, "{:.3f}"), e(x.aciklayanlar or "mod bazında sabit")]
                for x in inv[inv["secildi"]].itertuples()]
    asset_rows = [[f"<b>{a.id}</b>", e(a.name), e(a.zone), str(a.purdue), str(a.criticality), a.ip] for a in ASSETS.values()]
    body = f"""<main><h1>OT Sentinel — Otomotiv Fabrikası Anomali Tespit Panosu</h1>
<p class="sub">Test haftası {e(str(r['test']['timestamp'].iloc[0])[:10])} – {e(str(r['test']['timestamp'].iloc[-1])[:10])} ·
{len(r['test']):,} örnek · {s['oznitelik_sayisi']} öznitelik · {s['degismez_sayisi']} madenlenmiş proses değişmezi · tohum {s['seed']} · veri simülasyondur</p>
<div class="kpis">{''.join(f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in kpis)}</div>
<h2>Saldırı senaryoları ve tespit durumu</h2>
{_table(["#", "ATT&CK", "Hedef", "Senaryo", "Yakalandı", "Gecikme", "Önem", "Doğru varlık", "Doğru teknik"], sc_rows)}
<h2>Üretilen güvenlik olayları</h2>
{_table(["Olay", "Başlangıç", "Süre", "Önem", "Varlık", "Kök neden (öne çıkan öznitelikler)", "Aday teknik", "Gerçek"], inc_rows)}
<h2>Model karşılaştırması</h2>
{_table(["Model", "Kesinlik", "Duyarlılık", "F1", "ROC-AUC", "PR-AUC", "Senaryo", "Ort. gecikme", "Yanlış alarm/gün"], mod_rows)}
{''.join(_img(out / f) for f in figs if (out / f).exists())}
<h2>Madenlenen proses değişmezleri</h2>
{_table(["Hedef etiket", "Açıklama", "R²", "Açıklayan etiketler (standart katsayı)"], inv_rows)}
<h2>Varlık envanteri</h2>
{_table(["Varlık", "Tanım", "Bölge", "Purdue", "Kritiklik", "IP"], asset_rows)}
</main>"""
    path = out / "pano.html"
    path.write_text(f'<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    f"<title>OT Sentinel Panosu</title><style>{_CSS}</style>{body}</html>", encoding="utf-8")
    return path


def write_outputs(r, out: Path, ablation=None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    fig_process(r, out); fig_scores(r, out); fig_roc_pr(r, out); fig_heatmap(r, out); fig_case(r, out)
    figs = ["fig2_anomali_skorlari.png", "fig4_tespit_gecikmesi.png", "fig6_vaka_gizli_saldiri.png",
            "fig3_roc_pr.png", "fig1_proses_sinyalleri.png"]
    if ablation is not None:
        fig_ablation(r["results"], ablation["results"], out)
        figs.insert(3, "fig5_ablasyon.png")
        pd.concat([r["results"].assign(oznitelik="pencere+degismez"),
                   ablation["results"].assign(oznitelik="pencere")]).round(4).to_csv(out / "model_sonuclari.csv", index=False)
    else:
        r["results"].round(4).to_csv(out / "model_sonuclari.csv", index=False)
    r["matches"].to_csv(out / "senaryo_tespit.csv", index=False)
    r["sentinel"].fb.miner.table.round(4).to_csv(out / "degismezler.csv", index=False)
    (out / "olaylar.json").write_text(json.dumps(r["incidents"], ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "ozet.json").write_text(json.dumps(r["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    return write_html(r, out, figs)
