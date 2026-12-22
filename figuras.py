"""Figuras del informe (usa analisis.py)."""
import json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analisis import s, res, D
O = sys.argv[2] if len(sys.argv) > 2 else "figuras"; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.5, "lines.markersize": 4.5})
G = "#555555"; T5, T3 = (.01, .05, .1, .2, .3), (.05, .1, .2)
def coma(ax, x=True):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.yaxis.set_major_formatter(f)
    if x: ax.xaxis.set_major_formatter(f)
def serie(ax, e, m, xs, c, mk, lab, dx=0, col="acc", ls="-"):
    A = [s(e, m, 2, x, col) for x in xs]; ax.errorbar(np.array(xs) + dx, [a.mean() for a in A], [a.std(ddof=1) for a in A], color=c, marker=mk, ls=ls, label=lab, capsize=2, elinewidth=.8)
def refs(ax, svm=True):
    ax.axhline(s("E1", "ideal").mean(), color=G, ls="--", lw=1, label="E1 (sin ruido)")
    if svm: ax.axhline(s("SVM", "SVM", 0).mean(), color=G, ls=":", lw=1.2, label="SVM")
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
for m, c, k, dx, l in (("N1", "#257de0", "o", -.003, "N1: solo 1 qubit"), ("N2", "#f47230", "s", 0, "N2: solo 2 qubits"), ("N12", "#00b894", "^", .003, "N12: ambas")): serie(ax[0], "E2", m, T5, c, k, l, dx)
for m, c, k, dx, l in (("M2", "#ee7fac", "o", -.003, "M2: inversión de bit"), ("M3", "#008a17", "s", 0, "M3: relajación térmica"), ("M4", "#6a4ce2", "^", .003, "M4: error de lectura")): serie(ax[1], "E2", m, T3, c, k, l, dx)
a = s("E2", "M5"); ax[1].errorbar([res.loc[("E2", "M5", 2, -1), "eps"]], [a.mean()], [a.std(ddof=1)], color="black", marker="D", ls="", capsize=2, elinewidth=.8, label="M5: dispositivo")
for i, t in enumerate(("(a) M1, despolarización", "(b) M2 a M5")):
    refs(ax[i]); ax[i].set_title(t, fontsize=8); ax[i].set_xlabel(r"Intensidad efectiva $\varepsilon$"); ax[i].set_ylim(.8, .98); ax[i].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05)); ax[i].set_xlim(0, .315); coma(ax[i]); ax[i].legend(loc="lower left", ncol=2 if i else 1)
ax[0].set_ylabel("Exactitud"); fig.tight_layout(); fig.savefig(f"{O}/fig_res_exactitud.png", dpi=300)
fig, ax = plt.subplots(figsize=(3.45, 2.6))
serie(ax, "E2", "N12", T5, "#00b894", "^", "E2: ruido solo al evaluar", -.003)
serie(ax, "E3x", "N12", T5, "#257de0", "o", "Control: entrenado con ruido, sin shots", 0)
serie(ax, "E3", "N12", T5, "#f47230", "s", "E3: entrenado con ruido y shots", .003)
refs(ax, False); ax.set_ylim(.6, .97); ax.set_xlim(0, .315); coma(ax); ax.set_xlabel(r"Intensidad efectiva $\varepsilon$"); ax.set_ylabel("Exactitud"); ax.legend(loc="lower left"); fig.tight_layout(); fig.savefig(f"{O}/fig_res_e3.png", dpi=300)
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.35)); Ls = (1, 2, 3, 4)
for e, m, c, k, l, dx in (("E1", "ideal", G, "o", "E1", -.06), ("E2", "B1", "#257de0", "s", "B1", 0), ("E2", "B3", "#f47230", "^", "B3", .06)):
    for i, q in enumerate(("acc", "ce")):
        A = [s(e, m, L, c=q) for L in Ls]; ax[i].errorbar(np.array(Ls) + dx, [a.mean() for a in A], [a.std(ddof=1) for a in A], color=c, marker=k, capsize=2, elinewidth=.8, label=l)
for i, t in enumerate(("Exactitud", "Entropía cruzada")): ax[i].set_title(t, fontsize=8); ax[i].set_xlabel("Capas $L$"); ax[i].set_xticks(Ls); coma(ax[i], False)
ax[0].legend(loc="lower right"); fig.tight_layout(); fig.savefig(f"{O}/fig_res_profundidad.png", dpi=300)
C = json.load(open(f"{D}/matrices_confusion.json")); nom = ["set.", "vers.", "virg."]
fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.05))
for a, (k, t) in zip(ax, (("E1|ideal|2|-1.0", "E1: sin ruido"), ("E2|N12|2|0.3", r"E2: N12, $\varepsilon=0{,}30$"), ("E3|N12|2|0.3", r"E3: N12, $\varepsilon=0{,}30$"), ("SVM|SVM|0|-1.0", "SVM"))):
    M = np.array(C[k]); a.imshow(M, cmap="Blues", vmin=0, vmax=50); a.grid(False); a.set_title(t, fontsize=8); a.set_xticks(range(3), nom); a.set_yticks(range(3), nom); a.set_xlabel("Predicha")
    for i in range(3):
        for j in range(3): a.text(j, i, f"{M[i, j]:.1f}".replace(".", ","), ha="center", va="center", color="white" if M[i, j] > 27 else "black")
ax[0].set_ylabel("Real"); fig.tight_layout(); fig.savefig(f"{O}/fig_res_confusion.png", dpi=300)
