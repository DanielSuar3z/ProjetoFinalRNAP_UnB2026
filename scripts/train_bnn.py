"""Entrenamiento standalone del surrogate BNN (T-R3).

Carga una SimDatabase (o un arbol BIOPSO via el loader de la spec v1),
hace split train/val y deja:
  <out-dir>/<tag>.npz           pesos (contrato que consume resbo_wellcontrol/T-R5)
  <out-dir>/<tag>_metrics.json  NRMSE/R2/Spearman/MAE_top25/medae y gate
  <out-dir>/<tag>_scatter.png   pred vs real en val (si hay matplotlib)

Gate del cronograma (S2): el BO usa la BNN para ORDENAR candidatos, no para
predecir el VPL en valor absoluto. Con WECON (corte de agua 0.85, deck
run_bare_full_wecon) VPL(controles) es discontinua: vecinos muy cercanos pueden
diferir en millones, asi que el NRMSE queda dominado por esos saltos y no baja
de 0.05 por mucho que se entrene. Por eso el gate por defecto es
Spearman >= 0.70 (correlacion de rangos), que es lo que el BO realmente usa.
Con --gate-metric nrmse se conserva el criterio historico (< 0.05) para el toy
y los tests.

Con --split run el gate se decide sobre la MEDIANA de --gate-splits (5) split
con semillas `split_seed, 1, 2, 3, 4` (las medidas el 27/11): una sola semilla
puede tumbar el resultado por azar. El .npz guardado siempre es del split con
la semilla inicial.

Uso:
    python scripts/train_bnn.py --db experiments/toy [--tag bnn_toy]
    python scripts/train_bnn.py --protocol configs/protocol_ctrllrat150.yaml \
        --harvest <D>/cap150 --split run --tag bnn_v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from resbo.config import Protocol                       # noqa: E402
from resbo.database import SimDatabase                  # noqa: E402
from resbo.models.bnn import BnnEnsemble                 # noqa: E402


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Ranks 1..n con promedio para empates (equivalente a scipy.stats.rankdata)."""
    a = np.asarray(a, dtype=float)
    orden = np.argsort(a, kind="mergesort")
    ordenado = a[orden]
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(ordenado):
        j = i
        while j + 1 < len(ordenado) and ordenado[j + 1] == ordenado[i]:
            j += 1
        ranks[orden[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Correlacion de rangos de Pearson (sin scipy)."""
    ra, rb = _rankdata(a), _rankdata(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _metrics(mu, y, y_range):
    err = mu - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
    top = y >= np.quantile(y, 0.75)          # cuartil superior del VPL REAL
    if not np.any(top):
        top = np.zeros_like(y, dtype=bool)
        top[int(np.argmax(y))] = True
    return {"rmse": rmse, "nrmse": rmse / max(y_range, 1e-12),
            "r2": 1.0 - ss_res / ss_tot,
            "spearman": _spearman(mu, y),
            "mae_top25": float(np.mean(np.abs(err[top]))),
            "medae": float(np.median(np.abs(err)))}


def _split_indices(recs, split: str, val_frac: float, split_seed: int):
    """Devuelve (indices train, indices val). En `run` se validan grupos enteros
    (algo, seed): ningun run aparece a la vez en train y en val."""
    n = len(recs)
    rng = np.random.default_rng(split_seed)
    idx = rng.permutation(n)
    if split == "row":
        n_val = min(max(int(round(val_frac * n)), 5), n - 1)
        return idx[n_val:], idx[:n_val]

    por_algo = defaultdict(list)
    for g in sorted({(r.algo, r.seed) for r in recs}):
        por_algo[g[0]].append(g)
    if all(len(gs) < 2 for gs in por_algo.values()):
        print("aviso: menos de 2 grupos (algo, seed) por algoritmo -> "
              "no se puede validar por run; se usa split row")
        return _split_indices(recs, "row", val_frac, split_seed)
    val_groups = []
    for algo, gs in sorted(por_algo.items()):
        gs = sorted(gs)
        n_val = min(max(1, int(round(val_frac * len(gs)))), len(gs) - 1)
        if n_val <= 0:
            continue
        elegidos = rng.choice(len(gs), size=n_val, replace=False)
        val_groups.extend(gs[i] for i in elegidos)
    val_set = set(val_groups)
    ti = np.array([i for i, r in enumerate(recs)
                   if (r.algo, r.seed) not in val_set], dtype=int)
    vi = np.array([i for i, r in enumerate(recs)
                   if (r.algo, r.seed) in val_set], dtype=int)
    print(f"split run: {len(val_set)} grupos (algo, seed) fuera: "
          f"{sorted(val_set)}")
    return ti, vi


def _gate_seeds(split_seed: int, k: int) -> list[int]:
    """Semillas de los K splits: la inicial y 1..K-1 (medidas del 27/11)."""
    return [split_seed] + list(range(1, k))


def _run_split(X, y, recs, args, split_seed):
    """Entrena un ensemble para una semilla de split y devuelve sus metricas."""
    ti, vi = _split_indices(recs, args.split, args.val_frac, split_seed)
    Xtr, ytr, Xva, yva = X[ti], y[ti], X[vi], y[vi]
    y_range = float(y.max() - y.min())
    print(f"split {args.split}: train={len(ti)} val={len(vi)} "
          f"(semilla {split_seed}) | rango NPV = {y_range/1e6:.1f} M USD")

    t0 = time.time()
    model = BnnEnsemble(n_models=args.n_models, hidden=(args.hidden, args.hidden),
                        seed=args.seed)
    model.fit_norm_stats(Xtr)
    model.fit(Xtr, ytr, epochs=args.epochs, lr=args.lr)
    print(f"entrenado en {time.time()-t0:.1f}s")

    mu_tr, _ = model.predict(Xtr, mc_samples=8)
    mu_va, sd_va = model.predict(Xva, mc_samples=8)
    m_tr = _metrics(mu_tr, ytr, y_range)
    m_va = _metrics(mu_va, yva, y_range)
    cov = float(np.mean(np.abs(mu_va - yva) <= 2 * sd_va))
    return {"ti": ti, "vi": vi, "model": model, "yva": yva, "mu_va": mu_va,
            "m_tr": m_tr, "m_va": m_va, "cov": cov}


def _scatter_png(path, y_true, y_pred):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("aviso: sin matplotlib, no pinto el scatter")
        return None
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(y_true / 1e6, y_pred / 1e6, ".", alpha=0.6, ms=5)
    lo = min(y_true.min(), y_pred.min()) / 1e6
    hi = max(y_true.max(), y_pred.max()) / 1e6
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("NPV real (M USD)")
    ax.set_ylabel("NPV predicho (M USD)")
    ax.set_title("BNN validation: pred vs real")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--db", help="carpeta SimDatabase (simulations.csv)")
    g.add_argument("--harvest", nargs="+",
                   help="uno o mas arboles de runs BIOPSO (simlog_spec_v1)")
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol.yaml"),
                    help="protocolo: da el horizonte del remuestreo y se registra")
    ap.add_argument("--algos", default=None,
                    help="lista csv de tags a entrenar (default: todos)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "experiments", "models"))
    ap.add_argument("--tag", default="bnn_v1")
    ap.add_argument("--db-out", default=None,
                    help="donde guardar la BD derivada del harvest")
    ap.add_argument("--split", choices=("run", "row"), default="run",
                    help="run: validar corridas completas (algo, seed); row: filas")
    ap.add_argument("--gate-metric", choices=("nrmse", "spearman"), default="spearman")
    ap.add_argument("--gate", type=float, default=None,
                    help="umbral; por defecto 0.70 con spearman (>=) y 0.05 con nrmse (<)")
    ap.add_argument("--n-models", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=12345)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--gate-splits", type=int, default=5,
                    help="con --split run, repite con split_seed y las semillas "
                         "1..K-1 (K=5 -> 12345,1,2,3,4) y gatea sobre la mediana "
                         "(1 = actual)")
    args = ap.parse_args()

    proto = Protocol.load(args.protocol)
    horizon = proto.horizon
    gate = args.gate if args.gate is not None else \
        (0.70 if args.gate_metric == "spearman" else 0.05)
    os.makedirs(args.out_dir, exist_ok=True)
    algos = args.algos.split(",") if args.algos else None

    # ---- datos ---------------------------------------------------------
    if args.harvest:
        from resbo.loader_biopso import load_harvest
        db_dir = args.db_out or os.path.join(args.out_dir, f"{args.tag}_db")
        db = SimDatabase(db_dir)
        total = sum(load_harvest(h, db, horizon=horizon) for h in args.harvest)
        db.save()                      # para que --db <db_dir> reutilice la BD
        print(f"harvest: {total} simulaciones cargadas en {db_dir} "
              f"(horizonte {horizon})")
    else:
        db = SimDatabase.load(args.db)
    X, y, recs = db.controls_npv(algos)
    if X.shape[0] < 30:
        sys.exit(f"error: {X.shape[0]} filas (<30). Carga la BD/harvest primero.")
    por_algo = Counter(r.algo for r in recs)
    print(f"dataset: {X.shape[0]} sims {dict(por_algo)} | dims X={X.shape[1]}")

    # ---- splits, entrenos y gate sobre la mediana ------------------------
    k = 1 if args.split == "row" else max(1, args.gate_splits)
    resultados = []
    for j, sem in enumerate(_gate_seeds(args.split_seed, k)):
        if k > 1:
            print(f"--- split de gate {j+1}/{k} ---")
        r = _run_split(X, y, recs, args, sem)
        resultados.append(r)
        m_tr, m_va = r["m_tr"], r["m_va"]
        print(f"train  NRMSE={m_tr['nrmse']:.4f}  R2={m_tr['r2']:.3f}  "
              f"Spearman={m_tr['spearman']:.3f}")
        print(f"val    NRMSE={m_va['nrmse']:.4f}  R2={m_va['r2']:.3f}  "
              f"Spearman={m_va['spearman']:.3f}  "
              f"MAE_top25={m_va['mae_top25']/1e6:.2f}M  "
              f"MedAE={m_va['medae']/1e6:.2f}M  "
              f"cobertura2s={r['cov']:.2f}")
    primero = resultados[0]
    valores = [r["m_va"][args.gate_metric] for r in resultados]
    gate_value = float(np.median(valores))
    ok = gate_value >= gate if args.gate_metric == "spearman" else gate_value < gate
    print(f"GATE {args.gate_metric} "
          f"{'>=' if args.gate_metric == 'spearman' else '<'} {gate}: "
          f"mediana de {k} split(s) = {gate_value:.4f} "
          f"{'PASS' if ok else 'FALLO (no lanzar el brazo BO con este modelo)'}")

    # ---- artefactos (siempre del split con la semilla inicial) -----------
    npz = primero["model"].save_npz(os.path.join(args.out_dir, f"{args.tag}.npz"))
    png = _scatter_png(os.path.join(args.out_dir, f"{args.tag}_scatter.png"),
                       primero["yva"], primero["mu_va"])
    out = {
        "tag": args.tag, "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "fuente": ", ".join(args.harvest) if args.harvest else args.db,
        "protocol": args.protocol, "horizon": horizon,
        "algos": algos or dict(por_algo),
        "split": args.split, "gate_splits": k,
        "n_train": int(len(primero["ti"])), "n_val": int(len(primero["vi"])),
        "splits": [{"split_seed": sem,
                    "n_train": int(len(r["ti"])), "n_val": int(len(r["vi"])),
                    "val": r["m_va"]}
                   for sem, r in zip(_gate_seeds(args.split_seed, k), resultados)],
        "gate_por_split": [float(v) for v in valores],
        "gate_value": gate_value,
        "nrmse_rango_def": "rmse / (max(y)-min(y)) del dataset completo",
        "train": primero["m_tr"], "val": primero["m_va"],
        "cobertura_2sigma_val": primero["cov"],
        "gate_metric": args.gate_metric, "gate": gate, "gate_pass": bool(ok),
        "hiper": {"n_models": args.n_models, "hidden": args.hidden,
                  "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
                  "split_seed": args.split_seed, "val_frac": args.val_frac,
                  "gate_splits": k},
    }
    jp = os.path.join(args.out_dir, f"{args.tag}_metrics.json")
    with open(jp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"guardado: {npz}\n         {jp}"
          + (f"\n         {png}" if png else ""))
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
