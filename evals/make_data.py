"""Génère les données des évaluations (reproductibles, graines fixes) et les valeurs de référence.

Usage : .venv/bin/python evals/make_data.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def main() -> None:
    import markov_ts.common as common

    tmp = Path(tempfile.mkdtemp())
    common.OUTPUT_DIR = tmp
    from markov_ts.backends.pmc import core as pmc
    from markov_ts.backends.pmm import core as pmm

    DATA.mkdir(exist_ok=True)
    ref: dict[str, object] = {}

    # PMM du papier (rétroaction forte) et HMM strict : X et Y observés.
    for name, p, seed in [("pmm_article_xy", (0.9, -0.2, 0.036, -0.38, -0.58), 2), ("hmm_strict_xy", (0.7, 0.3, 0.063, 0.21, 0.21), 1)]:
        s = pmm.simulate(*p, n_samples=2000, seed=seed)
        shutil.copy(s["fichier"], DATA / f"{name}.csv")
    # PMM modéré : X et Y, pour l'estimation.
    s = pmm.simulate(0.5, 0.3, 0.1, 0.4, 0.2, n_samples=5000, seed=7)
    shutil.copy(s["fichier"], DATA / "pmm_modere_xy.csv")
    # Série Y seule avec 15 % de trous (prévision).
    df = pd.read_csv(pmm.simulate(0.5, 0.3, 0.1, 0.4, 0.2, n_samples=400, seed=5)["fichier"])
    rng = np.random.default_rng(1)
    y = df["y"].to_numpy(copy=True)
    y[rng.random(y.size) < 0.15] = np.nan
    pd.DataFrame({"t": np.arange(y.size), "y": y}).to_csv(DATA / "serie_trous.csv", index=False)
    # Série à queues lourdes (Student t, 2 ddl).
    pd.DataFrame({"y": np.random.default_rng(0).standard_t(2, 2000)}).to_csv(DATA / "serie_queues_lourdes.csv", index=False)
    # PMC SP-2016 : observations seules + vérité terrain séparée.
    df = pd.read_csv(pmc.simulate("sp2016_gice_k2", N=3000, seed=1)["fichier"])
    df[["n", "Y"]].to_csv(DATA / "pmc_observations.csv", index=False)
    df[["n", "X"]].to_csv(DATA / "pmc_verite.csv", index=False)

    # Valeurs de référence calculées par les bibliothèques.
    t1 = pmm.reproduce_table1(n_exp=0)
    ref["Q25_table1"] = t1["forme_fermee"]
    m = pmm.theoretical_mse(0.5, 0.3, 0.1, 0.4, 0.2, n_samples=2000, start_predict_index=1999, compare_with_hmm=False)
    ref["Q16_mse_asymptotique_modere"] = m["mse_filtrage_X_asymptotique"]
    c = pmc.classify("sp2016_gice_k2", y_path=str(DATA / "pmc_observations.csv"), x_path=str(DATA / "pmc_verite.csv"))
    ref["Q7_taux_erreur_vrai_modele"] = c["taux_erreur"]
    (HERE / "references.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps(ref, indent=2))
    for p in sorted(DATA.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
