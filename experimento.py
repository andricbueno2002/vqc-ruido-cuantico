#!/usr/bin/env python3
"""Impacto del ruido cuántico en un VQC de 4 qubits (Iris). Diseño del informe (H1 a H4).

  E0 exacto sin ruido | E1 sin ruido, S shots | E2 ruido al evaluar | E3 ruido al entrenar y evaluar
  Experimento A: L=2, modelos M1 (N1, N2, N12), M2, M3, M4 calibrados a la misma intensidad efectiva
                 epsilon (TVD) y M5 (calibración del dispositivo tal cual).
  Control E3x:   como E3, pero entrenando con probabilidades exactas (separa ruido y shots).
  Experimento B: L=1..4 con parámetros físicos de ruido constantes.

El circuito se define y se traduce con Qiskit a las compuertas nativas de FakeManilaV2. Los canales de
ruido son objetos de Qiskit Aer. Para poder entrenar miles de veces, la evolución se calcula con las
matrices de transferencia de Pauli (PTM) de esos canales: da las probabilidades exactas con ruido, y los
S shots se obtienen por muestreo multinomial. `--validar` compara este cálculo con AerSimulator.

Uso:  python experimento.py --validar
      python experimento.py --repeticiones 1     (prueba)
      python experimento.py                      (completo: 10 repeticiones x 5 pliegues)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, platform, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import PTM, SuperOp, Operator
from qiskit.circuit.library import SXGate, XGate, CXGate, RZGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, ReadoutError, depolarizing_error, pauli_error,
                              thermal_relaxation_error)
from qiskit_aer.noise.device import basic_device_gate_errors, basic_device_readout_errors
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from scipy.optimize import minimize
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

SEED, S, N = 42, 4096, 4
REPS, FOLDS, MEDICIONES = 10, 5, 20
MAXITER, TOL = 500, 1e-4
PISO = 1 / S                              # límite inferior de probabilidad en la entropía cruzada
EPS_M1, EPS_RED = [.01, .05, .10, .20, .30], [.05, .10, .20]
CONFIGS = [(k, e) for k in ("N1", "N2", "N12") for e in EPS_M1] + \
          [(k, e) for k in ("M2", "M3", "M4") for e in EPS_RED] + [("M5", None)]
VMAX = {"N1": 1., "N2": 1., "N12": 1., "M2": .5, "M3": 3000., "M4": .5}
B_NOISE = {"B1": (1e-3, 1e-2), "B3": (3e-3, 3e-2)}     # (p1, p2) constantes del Experimento B
BACKEND = FakeManilaV2()
PARES = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]   # qubits físicos 0-3 (cadena lineal)


# ---------------------------------------------------------------- circuito
def logico(L):
    x, th = ParameterVector("x", N), ParameterVector("t", 2 * N * L + N)
    qc, k = QuantumCircuit(N, N), 0
    for i in range(N): qc.rx(x[i], i)
    for _ in range(L):
        for i in range(N): qc.ry(th[k], i); k += 1
        for i in range(N): qc.rz(th[k], i); k += 1
        for i in range(N): qc.cx(i, (i + 1) % N)
    for i in range(N): qc.ry(th[k], i); k += 1
    qc.measure(range(N), range(N))
    return qc, x, th


@lru_cache(None)
def circuito(L):
    """Traducción a rz, sx, x, cx y a la conectividad del dispositivo (menos CNOT entre 100 semillas)."""
    qc, x, th = logico(L)
    cs = [transpile(qc, basis_gates=["rz", "sx", "x", "cx"], coupling_map=[list(p) for p in PARES],
                    initial_layout=list(range(N)), optimization_level=1, routing_method="sabre",
                    seed_transpiler=s) for s in range(100)]
    c = min(cs, key=lambda c: (c.count_ops()["cx"], c.count_ops().get("sx", 0)))
    return c, x, th


@lru_cache(None)
def programa(L):
    """Lista de operaciones: (compuerta, qubits, tipo de parámetro, índice, coeficiente, constante)."""
    c, x, th = circuito(L)
    ix, it = {p: i for i, p in enumerate(x)}, {p: i for i, p in enumerate(th)}
    ops, med = [], {}
    for ins in c.data:
        q = tuple(c.find_bit(b).index for b in ins.qubits)
        n = ins.operation.name
        if n == "measure": med[c.find_bit(ins.clbits[0]).index] = q[0]; continue
        if n == "barrier": continue
        if n != "rz": ops.append((n, q, None, 0, 0., 0.)); continue
        a = ins.operation.params[0]
        ps = list(getattr(a, "parameters", []))
        if not ps: ops.append((n, q, None, 0, 0., float(a))); continue
        assert len(ps) == 1
        f = lambda v: float(a.bind({ps[0]: v}))
        c0, c1 = f(0.), f(1.) - f(0.)
        assert abs(f(2.) - c0 - 2 * c1) < 1e-9
        ops.append((n, q, "x" if ps[0] in ix else "t", ix.get(ps[0], it.get(ps[0])), c1, c0))
    # separar la codificación (hasta la última rotación con x de cada qubit) del ansatz
    ult = {o[1][0]: i for i, o in enumerate(ops) if o[2] == "x"}
    pre = [o for i, o in enumerate(ops) if len(o[1]) == 1 and i <= ult[o[1][0]]]
    assert all(i > max(ult[q] for q in o[1]) for i, o in enumerate(ops) if o[0] == "cx")
    resto = [o for i, o in enumerate(ops) if not (len(o[1]) == 1 and i <= ult[o[1][0]])]
    capas, niv = {}, [0] * N        # capas alternadas: fijas F_l y rotaciones con parámetro P_l
    for o in resto:
        if o[2] == "t": capas.setdefault(("P", niv[o[1][0]]), []).append(o); niv[o[1][0]] += 1
        else:
            l = max(niv[q] for q in o[1]); capas.setdefault(("F", l), []).append(o)
            for q in o[1]: niv[q] = l
    return pre, capas, max(niv) + 1, [med[i] for i in range(N)]


# ---------------------------------------------------------------- ruido
@lru_cache(4096)
def ruido(kind, v=0.):
    """Devuelve ({(compuerta, qubits): QuantumError}, [matriz de lectura por qubit]) con objetos de Aer."""
    err, ro = {}, [np.eye(2)] * N
    uno, dos = [(q,) for q in range(N)], PARES
    if kind in ("N1", "N2", "N12", "B"):
        p1, p2 = {"N1": (v, 0), "N2": (0, v), "N12": (v / 10, v)}[kind] if kind != "B" else v
        for q in uno:
            if p1: err["sx", q] = err["x", q] = depolarizing_error(p1, 1)
        for q in dos:
            if p2: err["cx", q] = depolarizing_error(p2, 2)
    elif kind == "M2":                                   # q2 = v, q1 = v/10, independiente por qubit
        f = lambda p: pauli_error([("X", p), ("I", 1 - p)])
        for q in uno: err["sx", q] = err["x", q] = f(v / 10)
        for q in dos: err["cx", q] = f(v).tensor(f(v))
    elif kind == "M3":                                   # duraciones reales multiplicadas por v
        t = BACKEND.target
        T = [(t.qubit_properties[q].t1, t.qubit_properties[q].t2) for q in range(N)]
        e = lambda q, d: thermal_relaxation_error(T[q][0], min(T[q][1], 2 * T[q][0]), d * v)
        for q in uno:
            for g in ("sx", "x"): err[g, q] = e(q[0], t[g][q].duration)
        for q in dos:
            d = t["cx"][q].duration; err["cx", q] = e(q[1], d).tensor(e(q[0], d))
    elif kind == "M4": ro = [np.array([[1 - v, v], [v, 1 - v]])] * N
    elif kind == "M5":
        for g, q, e in basic_device_gate_errors(target=BACKEND.target):
            if g in ("sx", "x", "cx") and max(q) < N: err[g, tuple(q)] = e
        ro = [np.array(e.probabilities) for q, e in basic_device_readout_errors(target=BACKEND.target) if q[0] < N]
    return err, ro


def modelo_aer(kind, v):
    err, ro = ruido(kind, v); nm = NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    for (g, q), e in err.items(): nm.add_quantum_error(e, g, list(q))
    for q in range(N): nm.add_readout_error(ReadoutError(ro[q]), [q])
    return nm


@lru_cache(None)
def ptm0(n, a=0.):
    g = {"sx": SXGate(), "x": XGate(), "cx": CXGate(), "rz": RZGate(a)}[n]
    return np.real(PTM(SuperOp(Operator(g))).data)


@lru_cache(4096)
def ptms(kind, v):
    err, ro = ruido(kind, v); base = {id(e): e for e in err.values()}
    R = {i: np.real(PTM(SuperOp(e)).data) for i, e in base.items()}
    return {k: R[id(e)] @ ptm0(k[0]) for k, e in err.items()}, ro


def local(o, R): return R.get((o[0], o[1]), None) if (o[0], o[1]) in R else ptm0(o[0], o[5] if o[0] == "rz" else 0.)


def atras(E, o, M):
    """E (m,4,4,4,4) <- E * M: aplica por la izquierda la traspuesta del canal local."""
    if len(o[1]) == 1:
        a = 1 + o[1][0]
        return np.moveaxis(np.tensordot(E, M, (a, 0)), -1, a)
    a, b = 1 + o[1][0], 1 + o[1][1]
    r = np.tensordot(E, M.reshape(4, 4, 4, 4), ((b, a), (0, 1)))
    return np.moveaxis(r, (-2, -1), (b, a))


def rot(E, o, th):
    f = o[4] * th[o[3]] + o[5]; c, s = np.cos(f), np.sin(f)
    a = 1 + o[1][0]; ix = (slice(None),) * a
    X, Y = E[ix + (1,)], E[ix + (2,)]
    R = E.copy(); R[ix + (1,)] = c * X + s * Y; R[ix + (2,)] = c * Y - s * X
    return R


CLASE = np.zeros((16, 4))
for _b in range(16): CLASE[_b, 3 if _b == 15 else _b % 3] = 1      # 4 grupos: 3 clases y la cadena 1111


def observables(L, ro):
    med = programa(L)[3]; W = np.zeros((4,) + (2,) * N)              # ejes: qubits físicos
    for b in range(16):
        bits = [0] * N
        for c in range(N): bits[med[c]] = b >> c & 1
        W[(slice(None),) + tuple(bits)] = CLASE[b]
    for q in range(N): W = np.moveaxis(np.tensordot(W, ro[q], (1 + q, 1)), -1, 1 + q)
    Z = np.zeros((2, 4)); Z[0, 0] = Z[1, 0] = Z[0, 3] = 1; Z[1, 3] = -1
    for q in range(N): W = np.moveaxis(np.tensordot(W, Z / np.sqrt(2), (1 + q, 0)), -1, 1 + q)
    return W


class Modelo:
    """VQC con un ruido dado. rapido=True precalcula las capas fijas (conviene para entrenar)."""
    def __init__(s, L, kind="0", v=0., rapido=False):
        s.L = L; s.R, ro = ptms(kind, v); s.pre, s.capas, s.nc, _ = programa(L); s.O = observables(L, ro)
        s.F = None
        if rapido:
            I = np.eye(256).reshape(256, 4, 4, 4, 4); s.F = []
            for l in range(s.nc):
                E = I
                for o in reversed(s.capas.get(("F", l), [])): E = atras(E, o, local(o, s.R))
                s.F.append(E.reshape(256, 256))

    def entrada(s, X):
        V = np.zeros((N, len(X), 4)); V[:, :, 0] = V[:, :, 3] = 1 / np.sqrt(2)
        for o in s.pre:
            q = o[1][0]
            if o[2] == "x":
                f = o[4] * X[:, o[3]] + o[5]; c, d = np.cos(f), np.sin(f); a, b = V[q][:, 1].copy(), V[q][:, 2].copy()
                V[q][:, 1], V[q][:, 2] = c * a - d * b, d * a + c * b
            else: V[q] = V[q] @ local(o, s.R).T
        return np.einsum("na,nb,nc,nd->nabcd", *V).reshape(len(X), 256)

    def grupos(s, r, th):
        E = s.O
        for l in reversed(range(s.nc)):
            for o in s.capas.get(("P", l), []): E = rot(E, o, th)
            if s.F: E = (E.reshape(4, 256) @ s.F[l]).reshape(4, 4, 4, 4, 4)
            else:
                for o in reversed(s.capas.get(("F", l), [])): E = atras(E, o, local(o, s.R))
        return r @ E.reshape(4, 256).T


def clases(G): return G[:, :3] + G[:, 3:] / 3                        # 1111 se reparte entre las 3 clases
def muestrear(G, rng):
    G = np.clip(G, 0, None); return rng.multinomial(S, G / G.sum(1, keepdims=True)) / S
def ce(P, y): return float(-np.log(np.clip(P[np.arange(len(y)), y], PISO, None)).mean())


def entrenar(M, r, y, th0, rng=None):
    n = [0]
    def f(th):
        n[0] += 1; G = M.grupos(r, th)
        return ce(clases(muestrear(G, rng) if rng is not None else G), y)
    o = minimize(f, th0, method="COBYLA", tol=TOL, options={"maxiter": MAXITER})
    return o.x, n[0], float(o.fun)


def tvd(A, B): return float(np.abs(A - B).sum(1).mean() / 2)


def calibrar(kind, eps, L, th, Xc, P0):
    """Menor valor del parámetro cuya intensidad efectiva alcanza eps (o el de mayor epsilon posible)."""
    def g(v):
        M = Modelo(L, kind, v); return tvd(P0, clases(M.grupos(M.entrada(Xc), th)))
    grid = [float(v) for v in np.geomspace(1e-5 if kind != "M3" else 1e-1, 1, 30) * (VMAX[kind] if kind != "M3" else VMAX[kind])]
    a, mejor = 0., (0., 0.)
    for v in grid:
        e = g(v)
        if e > mejor[1]: mejor = (v, e)
        if e >= eps:
            b = v
            for _ in range(14):
                m = (a + b) / 2
                if g(m) >= eps: b = m
                else: a = m
            return b, g(b), True
        a = v
    return mejor[0], mejor[1], False


# ---------------------------------------------------------------- una partición
def evaluar(M, X, y, th, rng, exacto=False):
    G = M.grupos(M.entrada(X), th)
    Ps = [clases(G)] if exacto else [clases(muestrear(G, rng)) for _ in range(MEDICIONES)]
    cm = np.zeros((3, 3)); A, C, K = [], [], []
    for P in Ps:
        p = P.argmax(1); A.append((p == y).mean()); C.append(ce(P, y)); K.append(P.max(1).mean())
        np.add.at(cm, (y, p), 1 / len(Ps))
    return dict(acc=float(np.mean(A)), ce=float(np.mean(C)), conf=float(np.mean(K)), cm=cm.tolist(), accs=[float(a) for a in A])


CONTROL = [("N12", e) for e in EPS_M1] + [("M5", None)]


def control(rep, fold, kind, v, e, Xe, ye, Xt, yt):
    """Control exploratorio E3x: entrenar con ruido pero con probabilidades exactas (sin shots)."""
    sem = lambda *k: np.random.default_rng([SEED, rep, fold, *k])
    M = Modelo(2, kind, v, rapido=True); th0 = sem(2).uniform(0, 2 * np.pi, 4 * N + N)
    t, nf, fl = entrenar(M, M.entrada(Xe), ye, th0)
    return dict(r=evaluar(M, Xt, yt, t, sem(2, 1)), eps=e, v=v, nfev=nf, perdida=fl)


def datos(rep, fold):
    X, y = load_iris(return_X_y=True)
    tr, te = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + rep).split(X, y))[fold]
    en, ca = train_test_split(tr, test_size=24, stratify=y[tr], random_state=SEED + rep)   # 96 entrenar, 24 calibrar
    sc = MinMaxScaler((0, np.pi)).fit(X[en]); f = lambda i: np.clip(sc.transform(X[i]), 0, np.pi)
    return X, f(en), f(ca), f(te), y[en], y[te], te


def particion(arg):
    rep, fold = arg; t0 = time.time()
    X, Xe, Xc, Xt, ye, yt, te = datos(rep, fold)
    sem = lambda *k: np.random.default_rng([SEED, rep, fold, *k])
    filas, extra = [], {}
    def add(esc, mod, L, obj, r, **k): filas.append(dict(rep=rep, pliegue=fold, escenario=esc, modelo=mod, L=L, eps_obj=obj, **k, **r))
    TH = {}
    for L in (1, 2, 3, 4):
        M = Modelo(L, rapido=True); th0 = sem(L).uniform(0, 2 * np.pi, 2 * N * L + N); t = time.time()
        TH[L], nf, fl = entrenar(M, M.entrada(Xe), ye, th0); dt = time.time() - t
        add("E0", "ideal", L, None, evaluar(M, Xt, yt, TH[L], None, True), nfev=nf, perdida=fl, seg=dt)
        add("E1", "ideal", L, None, evaluar(M, Xt, yt, TH[L], sem(L, 1)))
        P0 = clases(M.grupos(M.entrada(Xc), TH[L]))
        for b, v in B_NOISE.items():                                               # Experimento B
            Mb = Modelo(L, "B", v); e = tvd(P0, clases(Mb.grupos(Mb.entrada(Xc), TH[L])))
            add("E2", b, L, None, evaluar(Mb, Xt, yt, TH[L], sem(L, 1)), eps=e)
        if L == 2: base, th02 = P0, th0
    th = TH[2]
    M = Modelo(2, rapido=True)                                                     # control: entrenar solo con shots
    t3, nf, fl = entrenar(M, M.entrada(Xe), ye, th02, sem(2, 2)); add("E3", "shots", 2, None, evaluar(M, Xt, yt, t3, sem(2, 1)), nfev=nf, perdida=fl)
    for kind, eps in CONFIGS:                                                      # Experimento A
        if kind == "M5":
            v, ok = 0., True; M = Modelo(2, "M5"); e = tvd(base, clases(M.grupos(M.entrada(Xc), th)))
        else: v, e, ok = calibrar(kind, eps, 2, th, Xc, base)
        M = Modelo(2, kind, v, rapido=True)
        add("E2", kind, 2, eps, evaluar(M, Xt, yt, th, sem(2, 1)), eps=e, v=v, alcanzado=ok)
        t3, nf, fl = entrenar(M, M.entrada(Xe), ye, th02, sem(2, 2))
        add("E3", kind, 2, eps, evaluar(M, Xt, yt, t3, sem(2, 1)), eps=e, v=v, alcanzado=ok, nfev=nf, perdida=fl)
    vs = {(f["modelo"], f["eps_obj"]): (f["v"], f["eps"]) for f in filas if f["escenario"] == "E2" and "v" in f}
    for kind, eps in CONTROL: add("E3x", kind, 2, eps, **control(rep, fold, kind, *vs[kind, eps], Xe, ye, Xt, yt))
    t = time.time()
    svm = GridSearchCV(SVC(), {"C": [.1, 1, 10, 100], "gamma": ["scale", .01, .1, 1]}, cv=StratifiedKFold(3, shuffle=True, random_state=SEED)).fit(Xe, ye)
    dt = time.time() - t; p = svm.predict(Xt); cm = np.zeros((3, 3)); np.add.at(cm, (yt, p), 1)
    add("SVM", "SVM", 0, None, dict(acc=float((p == yt).mean()), cm=cm.tolist()), seg=dt)
    if rep == 0: extra = dict(pliegue=fold, th={L: t.tolist() for L, t in TH.items()}, Xt=Xt.tolist(), yt=yt.tolist(), crudo=X[te].tolist())
    ptms.cache_clear(); ruido.cache_clear()
    return filas, extra, time.time() - t0


# ---------------------------------------------------------------- validación contra Qiskit Aer
def validar(shots=200000):
    rng = np.random.default_rng(1); out = {}
    for L, kind, v in [(2, "0", 0.), (4, "0", 0.), (2, "N1", .02), (2, "N2", .05), (2, "N12", .05), (2, "M2", .05),
                       (2, "M3", 20.), (2, "M4", .08), (2, "M5", 0.), (3, "B", (3e-3, 3e-2))]:
        c, px, pt = circuito(L); X = rng.uniform(0, np.pi, (6, N)); th = rng.uniform(0, 2 * np.pi, 2 * N * L + N)
        A = Modelo(L, kind, v); G = clases(A.grupos(A.entrada(X), th)); B = Modelo(L, kind, v, True)
        assert np.allclose(G, clases(B.grupos(B.entrada(X), th)))
        qs = [c.assign_parameters({**dict(zip(px, x)), **dict(zip(pt, th))}) for x in X]
        sim = AerSimulator(noise_model=modelo_aer(kind, v) if kind != "0" else None, seed_simulator=SEED)
        res = sim.run(qs, shots=shots).result(); P = np.zeros((6, 4))
        for i in range(6):
            for b, n in res.get_counts(i).items(): P[i] += CLASE[int(b, 2)] * n / shots
        d = float(np.abs(clases(P) - G).max()); out[f"L={L} {kind}"] = d
        print(f"  L={L} {kind:4s} diferencia máxima con AerSimulator ({shots} shots): {d:.4f}")
        assert d < .006
    m = float(np.abs(clases(np.array([CLASE.sum(0) / 16])) - 1 / 3).max()); assert m < 1e-12
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeticiones", type=int, default=REPS); ap.add_argument("--procesos", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="resultados"); ap.add_argument("--validar", action="store_true")
    a = ap.parse_args(); print("Validación contra Qiskit Aer:"); val = validar()
    comp = {L: dict(circuito(L)[0].count_ops()) for L in (1, 2, 3, 4)}
    for L in comp: comp[L] = {**{k: int(v) for k, v in comp[L].items()}, "cx_logicas": 4 * L, "parametros": 8 * L + 4}; print(f"  L={L}", comp[L])
    if a.validar: return
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); filas, extra, n = [], [], a.repeticiones * FOLDS
    with ProcessPoolExecutor(a.procesos) as ex:
        for i, (f, e, s) in enumerate(ex.map(particion, [(r, k) for r in range(a.repeticiones) for k in range(FOLDS)])):
            filas += f; extra += [e] if e else []; print(f"partición {i + 1}/{n} lista ({s:.0f} s; total {(time.time() - t0) / 60:.1f} min)", flush=True)
            json.dump(filas, open(f"{a.out}/datos_crudos.json", "w"))
    json.dump(extra, open(f"{a.out}/modelos_entrenados.json", "w"))
    t = BACKEND.target
    json.dump(dict(versiones={**{p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "scikit-learn", "scipy", "numpy")}, "python": platform.python_version()},
                   config=dict(SEED=SEED, S=S, repeticiones=a.repeticiones, pliegues=FOLDS, mediciones=MEDICIONES, maxiter=MAXITER, tol=TOL, B=B_NOISE),
                   dispositivo=dict(nombre=BACKEND.name, qubits=[dict(T1_us=t.qubit_properties[q].t1 * 1e6, T2_us=t.qubit_properties[q].t2 * 1e6, sx_error=t["sx"][(q,)].error, lectura=t["measure"][(q,)].error) for q in range(N)],
                                    cx={str(p): dict(error=t["cx"][p].error, ns=t["cx"][p].duration * 1e9) for p in PARES}),
                   circuitos=comp, validacion=val, minutos=(time.time() - t0) / 60), open(f"{a.out}/registro.json", "w"), indent=1, ensure_ascii=False)
    print("Listo. Ahora: python analisis.py")


if __name__ == "__main__":
    main()
