#!/usr/bin/env python3
"""Tablas, pruebas estadísticas y figuras a partir de resultados/datos_crudos.json."""
import json, sys
import numpy as np, pandas as pd
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else "resultados"
d = pd.DataFrame(json.load(open(f"{D}/datos_crudos.json")))
d["eps_obj"] = d["eps_obj"].fillna(-1)
KEY = ["escenario", "modelo", "L", "eps_obj"]
rep = d.groupby(KEY + ["rep"])[["acc", "ce", "conf", "eps", "v", "perdida", "nfev", "seg"]].mean()   # unidad: promedio de cada repetición
def s(e, m, L=2, x=-1, c="acc"): return rep.loc[(e, m, L, x)][c].to_numpy()
def wil(a, b):
    z = np.round(a - b, 12)
    return 1. if not z.any() else float(stats.wilcoxon(z, zero_method="wilcox", method="exact" if len(set(abs(z[z != 0]))) == (z != 0).sum() else "auto").pvalue)
def ic(z): h = stats.t.ppf(.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z)); return z.mean() - h, z.mean() + h
def holm(p):
    p = np.array(p); o = p.argsort(); r = np.empty(len(p)); m = 0.
    for i, k in enumerate(o): m = max(m, min(1., (len(p) - i) * p[k])); r[k] = m
    return r
def tabla(filas):
    t = pd.DataFrame(filas); t["p_holm"] = holm(t["p"]); return t
def comp(n, a, b, **k):
    z = a - b; l, h = ic(z); return dict(comparacion=n, **k, media_a=a.mean(), media_b=b.mean(), dif=z.mean(), ic_inf=l, ic_sup=h, p=wil(a, b))
res = rep.groupby(KEY).agg(acc=("acc", "mean"), desv=("acc", "std"), ce=("ce", "mean"), conf=("conf", "mean"), eps=("eps", "mean"), v=("v", "mean"), perdida=("perdida", "mean"), nfev=("nfev", "mean"), seg=("seg", "mean"))
res["alcanzado"] = d[d.escenario.isin(["E2", "E3"])].groupby(KEY)["alcanzado"].apply(lambda x: x.dropna().astype(bool).mean() if x.notna().any() else np.nan)
res.round(5).to_csv(f"{D}/resumen.csv", encoding="utf-8-sig")
cfg = [(m, x) for (e, m, L, x) in res.index if e == "E2" and L == 2 and m not in ("B1", "B3")]
E1 = s("E1", "ideal")
H = {}
H["H1"] = tabla([comp(f"E1 - E2 {m} {x}", E1, s("E2", m, 2, x), modelo=m, eps=x) for m, x in cfg])
H["H2"] = tabla([comp(f"E2 N1 - N2 {x}", s("E2", "N1", 2, x), s("E2", "N2", 2, x), eps=x) for x in (.01, .05, .1, .2, .3)])
H["H3"] = tabla([comp(f"E1 - E2 {b} L={L}", s("E1", "ideal", L), s("E2", b, L), modelo=b, L=L) for b in ("B1", "B3") for L in (1, 2, 3, 4)])
H["H4"] = tabla([comp(f"E3 - E2 {m} {x}", s("E3", m, 2, x), s("E2", m, 2, x), modelo=m, eps=x) for m, x in cfg])
H["H4ce"] = tabla([comp(f"CE E3 - E2 {m} {x}", s("E3", m, 2, x, "ce"), s("E2", m, 2, x, "ce"), modelo=m, eps=x) for m, x in cfg])
H["H4c"] = tabla([comp(f"E3 {m} {x} - E3 solo shots", s("E3", m, 2, x), s("E3", "shots"), modelo=m, eps=x) for m, x in cfg])
H["H1ce"] = tabla([comp(f"CE E2 {m} {x} - E1", s("E2", m, 2, x, "ce"), s("E1", "ideal", c="ce"), modelo=m, eps=x) for m, x in cfg])
CT = [("N12", x) for x in (.01, .05, .1, .2, .3)] + [("M5", -1)]
H["ctl"] = tabla([comp(f"E3x - E2 {m} {x}", s("E3x", m, 2, x), s("E2", m, 2, x), modelo=m, eps=x) for m, x in CT])
H["ctlce"] = tabla([comp(f"CE E3x - E2 {m} {x}", s("E3x", m, 2, x, "ce"), s("E2", m, 2, x, "ce"), modelo=m, eps=x) for m, x in CT])
H["ref"] = tabla([comp("E0 - E1", s("E0", "ideal"), E1), comp("SVM - E1", s("SVM", "SVM", 0), E1), comp("E3 shots - E1", s("E3", "shots"), E1)])
for k, t in H.items(): t.round(5).to_csv(f"{D}/prueba_{k}.csv", index=False, encoding="utf-8-sig")
tend = {}
for m, xs in [(k, (.01, .05, .1, .2, .3)) for k in ("N1", "N2", "N12")] + [(k, (.05, .1, .2)) for k in ("M2", "M3", "M4")]:
    tend[f"H1 {m}"] = float(stats.page_trend_test(np.array([E1 - s("E2", m, 2, x) for x in xs]).T).pvalue)
for b in ("B1", "B3"): tend[f"H3 {b}"] = float(stats.page_trend_test(np.array([s("E1", "ideal", L) - s("E2", b, L) for L in (1, 2, 3, 4)]).T).pvalue)
json.dump(tend, open(f"{D}/tendencias.json", "w"), indent=1)
cms = {}
for k, g in d.groupby(KEY): cms["|".join(map(str, k))] = (np.sum([np.array(c) for c in g["cm"]], 0) / g.rep.nunique()).round(2).tolist()
json.dump(cms, open(f"{D}/matrices_confusion.json", "w"))
if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    print(res.round(3)); [print(k, "\n", t.drop(columns="comparacion" if "modelo" in t else []).round(4).to_string()) for k, t in H.items()]; print(tend)
