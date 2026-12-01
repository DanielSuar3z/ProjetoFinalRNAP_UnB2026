"""Tests rapidos del nucleo (sin MC2). Ejecutar: python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from resbo.analysis import auc, mannwhitney, rank_biserial  # noqa
from resbo.config import Protocol  # noqa
from resbo.prior import CRMModel  # noqa
from resbo.simulator import MockSimulator  # noqa

CFG = os.path.join(os.path.dirname(__file__), "..", "configs", "protocol.yaml")


def _proto():
    p = Protocol.load(CFG)
    p.d["budget"]["metaheuristics"] = {"pop": 5, "iters": 2}
    p.d["n_seeds"] = 1
    return p


def test_bounds_shape():
    p = _proto()
    lb, ub = p.bounds
    assert lb.shape == (12,) and ub.shape == (12,)
    assert np.all(lb < ub)


def test_mock_npv_finite():
    p = _proto()
    sim = MockSimulator(p, seed=1)
    lb, ub = p.bounds
    out = sim.evaluate(0.5 * (lb + ub))       # punto central de la caja
    assert np.isfinite(out["npv"])
    assert out["prod_curve"].shape == (p.n_prod, p.horizon)


def test_crm_recovers_connectivity_trend():
    """Con runs suficientemente variados, tau_fit correlaciona con tau_true."""
    p = _proto()
    sim = MockSimulator(p, seed=7)
    rng = np.random.default_rng(0)
    lb, ub = p.bounds
    X = lb + rng.random((40, 12)) * (ub - lb)
    curves = [sim.evaluate(x)["prod_curve"] for x in X]
    crm = CRMModel(p.n_inj, p.n_prod).fit(X, curves)
    r = np.corrcoef(crm.tau.ravel(), sim.tau_true.ravel())[0, 1]
    assert r > 0.4, f"CRM no recuper6 estructura (r={r:.2f})"


def test_mannwhitney_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(10, 1, 20)
    b = rng.normal(0, 1, 20)
    U, p = mannwhitney(a, b)
    assert p < 0.05
    assert rank_biserial(a, b) > 0.5


def test_pso_matches_repo_semantics():
    """PSO (version BIOPSO): w const, ancla en centro, pop*iters sims, max NPV."""
    from resbo.database import SimDatabase
    from resbo.pso import PSO
    import tempfile
    p = _proto()
    sim = MockSimulator(p, seed=3)
    with tempfile.TemporaryDirectory() as td:
        db = SimDatabase(td)
        pso = PSO(p, sim, db, seed=0)
        # defaults del repo
        assert (pso.w, pso.c1, pso.c2) == (0.7, 1.5, 1.5)
        best = pso.run()
        _, y, recs = db.controls_npv(["pso"])
        assert best == y.max()                       # maximiza NPV directo
        # PSO del repo evalua dentro del lazo: pop*iters sims (sin evaluacion
        # inicial separada como MFO/GWO)
        assert len(y) == p["budget"]["metaheuristics"]["pop"] * \
            p["budget"]["metaheuristics"]["iters"]
        # la particula 0 arranca anclada al control base del deck (79.5/395)
        it0 = [r for r in recs if r.iteration == 0]
        assert any(np.allclose(r.controls, p.base_controls) for r in it0)
        db.save()


def test_foa_elitism_and_budget():
    """FOA (version BIOPSO): elitismo puro + pop*iters sims + mosca 0 al centro."""
    from resbo.database import SimDatabase
    from resbo.foa import FOA
    import tempfile
    p = _proto()
    sim = MockSimulator(p, seed=5)
    with tempfile.TemporaryDirectory() as td:
        db = SimDatabase(td)
        foa = FOA(p, sim, db, seed=0)
        assert foa.step == 0.1                       # default del repo
        best = foa.run()
        _, y, recs = db.controls_npv(["foa"])
        assert best == y.max()
        budget = p["budget"]["metaheuristics"]
        assert len(y) == budget["pop"] * budget["iters"]
        # elitismo: el best-so-far por ronda nunca baja (mosca 0 = centro)
        per_it = {}
        for r in recs:
            per_it.setdefault(r.iteration, []).append(r.npv)
        bsf = np.maximum.accumulate([max(per_it[i]) for i in sorted(per_it)])
        assert np.all(np.diff(bsf) >= -1e-9)
        db.save()


def test_auc_monotone():
    h = [(i, float(i)) for i in range(1, 6)]
    assert auc(h) > 0


# ------------------------------------------------- T-R2: loader de artefactos BIOPSO

def test_loader_simlog_roundtrip():
    """Fixture spec-v1 -> SimDatabase: conteo, shapes y round-trip en disco."""
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import load_run, make_synthetic_run
    p = _proto()
    sim = MockSimulator(p, seed=42)
    with tempfile.TemporaryDirectory() as td:
        run = make_synthetic_run(os.path.join(td, "random", "run_01"),
                                 sim, p, seed=1, n_sims=12, agents_per_round=4)
        db = SimDatabase(os.path.join(td, "db"))
        n = load_run(run, "random", seed=7, db=db)
        assert n == 12 == len(db.records)
        r0 = db.records[0]
        assert r0.algo == "random" and r0.seed == 7 and r0.iteration == 1
        assert r0.controls.shape == (12,)
        assert len(r0.prod_curve) == p.n_prod * p.horizon
        assert np.any(r0.prod_curve > 0)
        # la etiqueta del harvest debe salir del padre (<root>/random/run_XX)
        from resbo.loader_biopso import load_harvest
        db2 = SimDatabase(os.path.join(td, "db2"))
        load_harvest(td, db2)
        assert {r.algo for r in db2.records} == {"random"}
        # persistencia del CSV del lado resbo
        db.save()
        db3 = SimDatabase.load(os.path.join(td, "db"))
        assert len(db3.records) == 12
        assert np.allclose(db3.records[5].controls, db.records[5].controls)
        assert db3.records[5].npv == db.records[5].npv


def test_loader_rejects_bad_artifacts():
    """Cabecera corrupta y wpr todo-ceros deben fallar ruidosamente (SpecViolation)."""
    import csv as _csv
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import SPEC_HEADER, SpecViolation, load_run
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "run_01")
        os.makedirs(bad)
        with open(os.path.join(bad, "simlog.csv"), "w") as f:
            f.write("iter,agente,x1\n1,0,1.0\n")
        try:
            load_run(bad, "x", 0, SimDatabase(os.path.join(td, "db1")))
            raise AssertionError("cabecera corrupta no fue rechazada")
        except SpecViolation:
            pass
        # npz con wpr todo-ceros (SUMMARY sin WWPR) -> rechazo (spec §2.5)
        zp = os.path.join(td, "run_02")
        os.makedirs(zp)
        with open(os.path.join(zp, "simlog.csv"), "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(SPEC_HEADER)
            w.writerow([1, 0] + ["1.0"] * 12 + ["1.0"])
        np.savez_compressed(os.path.join(zp, "sim_curves.npz"),
                            wpr=np.zeros((1, 4, 130)),
                            wir=np.ones((1, 8, 130)),
                            time_days=np.arange(130.0),
                            sim_index=np.arange(1),
                            producer_wells=np.array("p1 p2 p3 p4".split()),
                            injector_wells=np.array(f"i0 i1 i2 i3 i4 i5 i6 i7".split()))
        try:
            load_run(zp, "x", 0, SimDatabase(os.path.join(td, "db2")))
            raise AssertionError("wpr todo-ceros no fue rechazado")
        except SpecViolation:
            pass


def test_load_harvest_ctrllrat_etiquetas_y_seeds():
    """Experimentos <algo>_ctrllrat... -> algo correcto y 4 pares (algo, seed)."""
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import load_harvest, make_synthetic_run
    p = _proto()
    sim = MockSimulator(p, seed=11)
    with tempfile.TemporaryDirectory() as td:
        for algo in ("pso", "gwo"):
            base = os.path.join(td, f"{algo}_ctrllrat150_prod0_n5_20261120_000000",
                                "runs")
            for k in (1, 2):
                make_synthetic_run(os.path.join(base, f"run_{k:02d}"), sim, p,
                                   seed=k, n_sims=4, agents_per_round=2)
        db = SimDatabase(os.path.join(td, "db"))
        assert load_harvest(td, db) == 16
        assert {r.algo for r in db.records} == {"pso", "gwo"}
        pares = {(r.algo, r.seed) for r in db.records}
        assert len(pares) == 4, pares
        assert {(r.algo, r.seed) for r in db.records if r.algo == "gwo"} == \
            {("gwo", 1), ("gwo", 2)}


def test_load_harvest_root_es_el_experimento():
    """B.10: si --harvest apunta al experimento, el tag no se pierde."""
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import load_harvest, make_synthetic_run
    p = _proto()
    sim = MockSimulator(p, seed=13)
    with tempfile.TemporaryDirectory() as td:
        exps = {}
        for algo in ("pso", "gwo"):
            exp = os.path.join(td, f"{algo}_ctrllrat150_prod0_n5_20261120_000000")
            exps[algo] = exp
            for k in (1, 2):
                make_synthetic_run(os.path.join(exp, "runs", f"run_{k:02d}"),
                                   sim, p, seed=k, n_sims=4, agents_per_round=2)
        db = SimDatabase(os.path.join(td, "db"))
        for algo in ("pso", "gwo"):
            load_harvest(exps[algo], db)
        algos = {r.algo for r in db.records}
        assert algos == {"pso", "gwo"}
        assert not any(a.startswith("run_") for a in algos)
        assert {(r.algo, r.seed) for r in db.records} == \
            {("pso", 1), ("pso", 2), ("gwo", 1), ("gwo", 2)}


def test_loader_resample_361_irregulares():
    """361 pasos irregulares -> n_prod*120, con los extremos conservados."""
    import csv as _csv
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import SPEC_HEADER, load_run
    with tempfile.TemporaryDirectory() as td:
        n_sims, T, horizon = 2, 361, 120
        rng = np.random.default_rng(0)
        days = np.linspace(30.0, 3600.0, T)
        days[1:-1] += rng.uniform(-1.0, 1.0, T - 2)   # irregular, extremos fijos
        wpr = np.tile(np.linspace(10.0, 50.0, T), (n_sims, 4, 1))
        wir = np.ones((n_sims, 8, T))
        with open(os.path.join(td, "simlog.csv"), "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(SPEC_HEADER)
            for i in range(n_sims):
                w.writerow([1, i] + ["1.0"] * 12 + [repr(float(100.0 + i))])
        np.savez_compressed(os.path.join(td, "sim_curves.npz"),
                            wpr=wpr, wir=wir, time_days=days,
                            sim_index=np.arange(n_sims),
                            producer_wells=np.array("p1 p2 p3 p4".split()),
                            injector_wells=np.array([f"i{i}" for i in range(8)]))
        db = SimDatabase(os.path.join(td, "db"))
        assert load_run(td, "gwo", 7, db, horizon=horizon) == n_sims
        curvas = [r.prod_curve for r in db.records]
        assert all(c.shape == (4 * horizon,) for c in curvas)
        assert np.allclose(curvas[0].reshape(4, horizon)[:, -1], wpr[0, :, -1])
        assert np.allclose(curvas[0].reshape(4, horizon)[:, 0], wpr[0, :, 0])


def test_loader_rescue_run():
    """Ruta B (rescate T-B4): well_curves.csv + best_controls.json -> 1 fila."""
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import load_run, make_synthetic_run
    p = _proto()
    sim = MockSimulator(p, seed=42)
    with tempfile.TemporaryDirectory() as td:
        run = make_synthetic_run(os.path.join(td, "mfo", "run_02"),
                                 sim, p, seed=2, n_sims=8, rescue=True)
        db = SimDatabase(os.path.join(td, "db"))
        n = load_run(run, "mfo", seed=0, db=db)
        assert n == 1
        r = db.records[0]
        assert r.iteration == -1 and r.algo == "mfo"
        assert len(r.prod_curve) == p.n_prod * p.horizon
        assert np.any(r.prod_curve > 0)
        assert np.isfinite(r.npv)


# ------------------------------------------------------ T-R3: persistencia del BNN

def test_bnn_save_load_roundtrip():
    """save_npz/load_npz (allow_pickle=False) reproducen las predicciones base."""
    import tempfile
    from resbo.models.bnn import BnnEnsemble
    rng = np.random.default_rng(0)
    X = rng.random((40, 3))
    y = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * rng.normal(size=40)
    m = BnnEnsemble(n_models=2, hidden=(8, 8), seed=0)
    m.fit_norm_stats(X)
    m.fit(X, y, epochs=30)
    base_a = np.array([mod.predict(m._norm(X)) for mod in m.models])
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "bnn.npz")
        m.save_npz(path)
        m2 = BnnEnsemble.load_npz(path)
        base_b = np.array([mod.predict(m2._norm(X)) for mod in m2.models])
    assert np.allclose(base_a, base_b)
    assert (m2.x_sd > 0).all()
    mu, sd = m2.predict(X, mc_samples=8)
    assert mu.shape == (40,) and (sd >= 0).all()


def test_train_bnn_split_run_y_metricas():
    """El split run saca grupos (algo, seed) completos; metricas sin scipy."""
    import importlib.util
    import tempfile
    from resbo.database import SimDatabase
    spec = importlib.util.spec_from_file_location(
        "train_bnn_cli",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "train_bnn.py"))
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    with tempfile.TemporaryDirectory() as td:
        db = SimDatabase(td)
        for algo in ("gwo", "pso"):
            for seed in range(1, 6):
                for k in range(4):
                    db.add(algo, seed, k + 1, np.ones(12), float(seed * 100 + k))
        _X, y, recs = db.controls_npv()
        ti, vi = cli._split_indices(recs, "run", 0.2, 12345)
        tr = {(recs[i].algo, recs[i].seed) for i in ti}
        va = {(recs[i].algo, recs[i].seed) for i in vi}
        assert tr.isdisjoint(va)
        assert all(sum(1 for r in recs if (r.algo, r.seed) == g) == 4 for g in va)
    m = cli._metrics(y * 1.01 + 1.0, y, float(np.ptp(y)))
    assert {"nrmse", "r2", "spearman", "mae_top25", "medae"} <= set(m)
    assert abs(m["spearman"] - 1.0) < 1e-9
    assert m["medae"] >= 0.0


def test_crm_npz_roundtrip_and_mask():
    """crm_v1.npz: roundtrip exacto, well_mask persiste, schema ajeno rechazado."""
    import tempfile
    from resbo.prior import load_crm_npz, save_crm_npz
    crm = CRMModel(8, 4)
    rng = np.random.default_rng(0)
    crm.tau = rng.random((8, 4))
    crm.q0 = rng.random(4)
    crm.fit_r2 = np.array([0.9, 0.8, 0.5, 0.2])
    crm.n_runs_used = 123
    mask = (crm.fit_r2 >= 0.7).astype("int8")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "crm.npz")
        save_crm_npz(path, crm, mask, meta={"fuente": "test", "tau_full": crm.tau})
        crm2, mask2, meta2 = load_crm_npz(path)
        assert np.allclose(crm.tau, crm2.tau)
        assert np.allclose(crm.q0, crm2.q0)
        assert np.array_equal(mask, mask2) and mask2.tolist() == [1, 1, 0, 0]
        assert crm2.n_runs_used == 123 and meta2["fuente"] == "test"
        assert "tau_full" not in meta2          # se guardo como array, no en meta
        # columna de pozo fallido en cero -> el score ignora ese pozo
        crm2.tau[:, mask2 == 0] = 0.0
        x = np.r_[np.full(8, 100.0), np.full(4, 300.0)]
        s2 = crm2.score(x)
        crm3, _, _ = load_crm_npz(path)
        crm3.tau[:, 2:] = 0.0
        assert abs(s2 - crm3.score(x)) < 1e-12
        # schema ajeno
        np.savez(path, schema=np.array("crm_v0"))
        try:
            load_crm_npz(path)
            raise AssertionError("debio rechazar schema crm_v0")
        except ValueError:
            pass


def test_compare_arms_selfcheck():
    """T-R6/S5: el pipeline de agregado de los 6 brazos (scripts/compare_arms
    + analysis/compare.py) se auto-valida contra fixture: geometria resbo
    (ronda 0 DoE) y clasica conviviendo, AUC en sims (10 vs 6), rescate sin
    curvas que figura pero no enmascara, run_id duplicado (gana el ultimo),
    y la direccion del efecto (r_rb) y p de Mann-Whitney correctos."""
    import importlib.util
    from resbo.analysis import load_arm, run_compare
    spec = importlib.util.spec_from_file_location(
        "compare_arms_cli",
        os.path.join(os.path.dirname(__file__), "..", "scripts",
                     "compare_arms.py"))
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli._self_check() == 0
    # umbral opcional: la columna extra aparece solo si se pide
    import tempfile
    d = tempfile.mkdtemp()
    for nombre, base in (("a", 1.0e7), ("b", 0.9e7)):
        bd = os.path.join(d, nombre)
        os.makedirs(bd)
        with open(os.path.join(bd, "results.csv"), "w") as f:
            f.write("run_id,npv_final,elapsed_seconds,timestamp\n")
            for rid in (1, 2, 3):
                f.write(f"{rid},{base + rid * 1e5:.2f},1.0,x\n")
    arms = [load_arm("a", os.path.join(d, "a")),
            load_arm("b", os.path.join(d, "b"))]
    r = run_compare(arms, os.path.join(d, "out1"))
    assert "sims_al_umbral_mediana" not in r["filas"][0]
    r2 = run_compare(arms, os.path.join(d, "out2"), threshold=1.15e7)
    assert "sims_al_umbral_mediana" in r2["filas"][0]
    p = r2["pares"][0]
    assert p["comparacion"] == "a vs b" and p["r_biserial"] > 0


def _brazo_b12(base: str, npvs, iters, conv_rows, layout: str = "plano"):
    """Fixture minimo de un run con simlog + convergence (B.12)."""
    import csv as _csv
    from resbo.loader_biopso import SPEC_HEADER
    os.makedirs(base, exist_ok=True)
    if layout == "runs":
        rdir = os.path.join(base, "runs", "run_01")
    else:
        rdir = os.path.join(base, "run_01")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "simlog.csv"), "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(SPEC_HEADER)
        for it, v in zip(iters, npvs):
            w.writerow([it, 0] + ["1.0"] * 12 + [repr(float(v))])
    if conv_rows is not None:
        with open(os.path.join(rdir, "convergence.csv"), "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["iteration", "best_npv"])
            for it, best in conv_rows:
                w.writerow([it, repr(float(best))])
    with open(os.path.join(base, "results.csv"), "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["run_id", "npv_final", "elapsed_seconds", "timestamp"])
        w.writerow([1, repr(float(npvs[-1])), 1.0, "x"])


def test_load_arm_layouts_runs_y_plano_igual_auc():
    """B.12.1: base/runs/run_01 y base/run_01 dan la misma historia."""
    import tempfile
    from resbo.analysis.compare import load_arm
    from resbo.analysis.metrics import auc
    npvs = [1e7 + 1e5 * i for i in range(6)]
    with tempfile.TemporaryDirectory() as td:
        conv = [(1, max(npvs))]
        _brazo_b12(os.path.join(td, "plano"), npvs, [1] * 6, conv)
        _brazo_b12(os.path.join(td, "anidado"), npvs, [1] * 6, conv,
                   layout="runs")
        a = load_arm("a", os.path.join(td, "plano"))
        b = load_arm("b", os.path.join(td, "anidado"))
        assert a.sin_curvas == [] and b.sin_curvas == []
        assert a.histories[1] == b.histories[1]
        assert auc(a.histories[1]) == auc(b.histories[1])


def test_historia_por_simulacion_incluye_ronda_cero():
    """B.12.2: 4+3+3 sims -> 10 puntos; AUC = media del best-so-far."""
    import tempfile
    from resbo.analysis.compare import _historia
    from resbo.analysis.metrics import auc
    npvs = [1.4e7, 1.0e7, 1.2e7, 1.1e7,
            1.5e7, 1.3e7, 1.25e7,
            1.45e7, 1.35e7, 1.48e7]
    iters = [0] * 4 + [1] * 3 + [2] * 3
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "b")
        _brazo_b12(base, npvs, iters, [(1, max(npvs[:7])), (2, max(npvs))])
        h = _historia(os.path.join(base, "run_01"))
        esperado = np.maximum.accumulate(np.asarray(npvs, float))
        assert h is not None and len(h) == 10
        assert [n for n, _ in h] == list(range(1, 11))
        assert np.allclose([v for _, v in h], esperado)
        assert abs(auc(h) - float(esperado.mean())) < 1e-6


def test_historia_rechaza_convergence_inconsistente():
    """B.12.2: convergence con ronda inexistente o best distinto -> None."""
    import tempfile
    from resbo.analysis.compare import _historia
    npvs = [1e7, 1.1e7, 1.2e7]
    with tempfile.TemporaryDirectory() as td:
        b1 = os.path.join(td, "b1")
        _brazo_b12(b1, npvs, [1] * 3, [(1, max(npvs) + 100)])
        assert _historia(os.path.join(b1, "run_01")) is None
        b2 = os.path.join(td, "b2")
        _brazo_b12(b2, npvs, [1] * 3, [(9, max(npvs))])
        assert _historia(os.path.join(b2, "run_01")) is None
        b3 = os.path.join(td, "b3")
        _brazo_b12(b3, npvs, [1] * 3, None)
        assert _historia(os.path.join(b3, "run_01")) is None


def test_crm_bhp_regressor_and_row_constraint():
    """Caso tipo Flow: el BHP de cada productor mueve su caudal entre corridas.

    Sin el regresor de BHP esa varianza caia en el residuo (R2 bajo y tau
    sesgada). Con el ajuste conjunto: tau se recupera, cada fila suma <= 1,
    tau >= 0, y beta_bhp sale con el signo fisico (mas BHP -> menos caudal).
    """
    rng = np.random.default_rng(3)
    n_inj, n_prod, T, n = 8, 4, 60, 120
    tau_true = rng.uniform(0.2, 1.0, (n_inj, n_prod))
    tau_true = 0.9 * tau_true / tau_true.sum(axis=1, keepdims=True)
    beta_true = np.array([-0.8, -0.5, -1.1, -0.3])
    X = np.column_stack([rng.uniform(0, 150, (n, n_inj)),
                         rng.uniform(200, 395, (n, n_prod))])
    curves = []
    for x in X:
        q = x[:n_inj] @ tau_true + beta_true * x[n_inj:] + 400.0
        q = q + rng.normal(0, 1.0, n_prod)
        curves.append(np.repeat(q[:, None], T, axis=1))
    crm = CRMModel(n_inj, n_prod).fit(X, curves)
    assert (crm.tau >= 0).all()
    assert (crm.tau.sum(axis=1) <= 1.0 + 1e-9).all()
    assert crm.fit_r2.min() > 0.95, crm.fit_r2
    assert np.corrcoef(crm.tau.ravel(), tau_true.ravel())[0, 1] > 0.95
    assert np.allclose(crm.beta_bhp, beta_true, atol=0.05), crm.beta_bhp

    # La version previa (solo tasas, sin BHP) en el mismo caso: R2 se hunde
    R = X[:, :n_inj]
    Q = np.array([c[:, -1] for c in curves])
    A = np.hstack([R, np.ones((n, 1))])
    sol, *_ = np.linalg.lstsq(A, Q, rcond=None)
    res = Q - A @ sol
    r2_old = 1 - (res ** 2).sum(0) / ((Q - Q.mean(0)) ** 2).sum(0)
    assert r2_old.min() < 0.7, r2_old


def _cli(script: str, args: list[str], timeout: int = 300):
    """Ejecuta un script de scripts/ en subprocess y devuelve CompletedProcess."""
    import subprocess
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", script)
    return subprocess.run([sys.executable, path] + args,
                          capture_output=True, text=True, timeout=timeout)


def test_train_bnn_db_from_harvest_roundtrip():
    """B.11.3: la BD que crea --harvest debe recargarse con --db."""
    import re
    import tempfile
    from resbo.database import SimDatabase
    from resbo.loader_biopso import make_synthetic_run
    from resbo.simulator import MockSimulator
    p = _proto()
    sim = MockSimulator(p, seed=17)
    rapidas = ["--protocol", CFG, "--split", "run", "--gate", "-1",
               "--epochs", "10", "--hidden", "4", "--n-models", "1",
               "--gate-splits", "1"]
    with tempfile.TemporaryDirectory() as td:
        exp = os.path.join(td, "gwo_ctrllrat150_prod0_n5_20261120_000000")
        for k in (1, 2):
            make_synthetic_run(os.path.join(exp, "runs", f"run_{k:02d}"),
                               sim, p, seed=k, n_sims=20, agents_per_round=5)
        r1 = _cli("train_bnn.py", ["--harvest", exp, "--out-dir",
                                   os.path.join(td, "out"), "--tag", "dbtest"]
                  + rapidas)
        assert r1.returncode == 0, r1.stderr
        dbdir = os.path.join(td, "out", "dbtest_db")
        assert os.path.exists(os.path.join(dbdir, "simulations.csv"))
        r2 = _cli("train_bnn.py", ["--db", dbdir, "--out-dir",
                                   os.path.join(td, "out2"), "--tag", "dbtest2"]
                  + rapidas)
        assert r2.returncode == 0, r2.stderr
        n1 = int(re.search(r"dataset: (\d+) sims", r1.stdout).group(1))
        n2 = int(re.search(r"dataset: (\d+) sims", r2.stdout).group(1))
        assert n1 == n2 == 40
        assert len(SimDatabase.load(dbdir).records) == 40


def test_train_bnn_gate_splits_mediana():
    """B.11.2: K splits consecutivos, gate sobre la mediana; row lo ignora."""
    import json
    import tempfile
    from resbo.database import SimDatabase
    rapidas = ["--protocol", CFG, "--gate", "-1", "--epochs", "10",
               "--hidden", "4", "--n-models", "1"]
    with tempfile.TemporaryDirectory() as td:
        db = SimDatabase(td)
        for algo in ("gwo", "pso"):
            for seed in range(1, 5):
                for k in range(5):
                    db.add(algo, seed, k + 1, np.linspace(0, 60, 12) + seed,
                           float(seed * 100 + k))
        db.save()
        r = _cli("train_bnn.py", ["--db", td, "--split", "run", "--gate-splits", "3",
                                  "--out-dir", os.path.join(td, "k3"), "--tag", "k3"]
                 + rapidas)
        assert r.returncode == 0, r.stderr
        m = json.load(open(os.path.join(td, "k3", "k3_metrics.json")))
        assert m["gate_splits"] == 3
        assert [s["split_seed"] for s in m["splits"]] == [12345, 1, 2]
        assert len(m["gate_por_split"]) == 3
        assert abs(m["gate_value"] -
                   float(np.median(m["gate_por_split"]))) < 1e-12
        assert os.path.exists(os.path.join(td, "k3", "k3.npz"))

        r2 = _cli("train_bnn.py", ["--db", td, "--split", "row", "--gate-splits", "3",
                                   "--out-dir", os.path.join(td, "row"), "--tag", "row"]
                  + rapidas)
        assert r2.returncode == 0, r2.stderr
        m2 = json.load(open(os.path.join(td, "row", "row_metrics.json")))
        assert m2["gate_splits"] == 1 and len(m2["gate_por_split"]) == 1


def test_export_deploy_sin_prior():
    """B.11.1: sin prior, un CRM reprobado no aborta y no se copia; sin el flag, 2."""
    import json
    import tempfile
    from resbo.database import SimDatabase
    from resbo.models.bnn import BnnEnsemble
    from resbo.prior import save_crm_npz
    with tempfile.TemporaryDirectory() as td:
        dbdir = os.path.join(td, "db")
        db = SimDatabase(dbdir)
        for i in range(32):
            db.add("gwo", 1, i + 1, np.linspace(0, 60, 12), float(1e7 + i))
        db.save()
        crm = CRMModel(8, 4)
        crm.fit_r2 = np.full(4, 0.2)
        crmp = os.path.join(td, "crm_v1.npz")
        save_crm_npz(crmp, crm, np.zeros(4, dtype="int8"),
                     meta={"fuente": "test"})
        json.dump({"gate_pass": False, "gate_nrmse": 0.2},
                  open(os.path.join(td, "crm_v1_metrics.json"), "w"))
        Xb = np.random.default_rng(0).random((12, 3))
        bnn = BnnEnsemble(n_models=1, hidden=(4, 4), seed=0)
        bnn.fit_norm_stats(Xb)
        bnn.fit(Xb, Xb[:, 0], epochs=5)
        bnnp = os.path.join(td, "bnn_v1.npz")
        bnn.save_npz(bnnp)
        json.dump({"gate_metric": "spearman", "gate": 0.7, "gate_pass": True,
                   "gate_value": 0.9, "gate_splits": 5,
                   "val": {"spearman": 0.5}},
                  open(os.path.join(td, "bnn_v1_metrics.json"), "w"))
        base = ["--db", dbdir, "--protocol", CFG, "--bnn", bnnp]
        r1 = _cli("export_deploy.py", base + ["--sin-prior", "--crm", crmp,
                                              "--out-dir", os.path.join(td, "d1")])
        assert r1.returncode == 0, r1.stderr
        assert not os.path.exists(os.path.join(td, "d1", "crm_v1.npz"))
        assert os.path.exists(os.path.join(td, "d1", "data_v1.npz"))
        assert os.path.exists(os.path.join(td, "d1", "bnn_v1.npz"))
        man = json.load(open(os.path.join(td, "d1", "deploy_manifest.json")))
        assert man["prior"] == "deshabilitado"
        assert man["crm"]["motivo"] == "gate CRM fallido"
        assert man["archivos"]["crm_v1.npz"] is None

        r2 = _cli("export_deploy.py", base + ["--crm", crmp,
                                              "--out-dir", os.path.join(td, "d2")])
        assert r2.returncode == 2, (r2.stdout, r2.stderr)


def test_equivalence_bootstrap_distingue_equivalencia_de_no_significancia():
    """p > 0.05 no es equivalencia: la prueba con margen delta si lo distingue."""
    from resbo.analysis import equivalence_bootstrap
    rng = np.random.default_rng(0)
    base = 1.6e7
    delta = 0.02 * base                                   # 320k USD
    a = base + rng.normal(0, 5e4, 20)
    b = base + rng.normal(0, 5e4, 20)
    assert equivalence_bootstrap(a, b, delta)["equivalente"]
    # desplazamiento real de 3 % -> no equivalente
    c = base * 1.03 + rng.normal(0, 5e4, 20)
    assert not equivalence_bootstrap(c, b, delta)["equivalente"]
    # N chico y ruidoso: Mann-Whitney no rechaza, pero el IC es ancho y la
    # equivalencia TAMPOCO se puede afirmar (el caso que el p ocultaba)
    d = base + rng.normal(0, 6e5, 4)
    e = base + rng.normal(0, 6e5, 4)
    _, p = mannwhitney(d, e)
    r = equivalence_bootstrap(d, e, delta)
    assert p > 0.05 and not r["equivalente"], (p, r)
    assert r["ic_lo"] <= r["diff_mediana"] <= r["ic_hi"]
