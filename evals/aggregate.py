"""Stabilité de l'agent sur plusieurs campagnes : taux de réussite par question, critères qui échouent, coût.

Usage : python evals/aggregate.py evals/results/<run1> evals/results/<run2> … [--out evals/results/stabilite.md]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def aggregate(run_dirs: list[Path]) -> str:
    per_q: dict[str, list[dict]] = defaultdict(list)
    cats: dict[str, str] = {}
    for d in run_dirs:
        for r in json.loads((d / "resultats.json").read_text(encoding="utf-8")):
            per_q[r["id"]].append(r)
            cats[r["id"]] = r["categorie"]
    n_runs = len(run_dirs)
    total = sum(len(v) for v in per_q.values())
    ok = sum(r["reussi"] for v in per_q.values() for r in v)
    cost = sum(r["cout_usd"] or 0 for v in per_q.values() for r in v)
    always = sum(all(r["reussi"] for r in v) for v in per_q.values())
    lines = [
        f"# Stabilité de l'agent markov-ts — {n_runs} campagnes",
        "",
        f"Campagnes : {', '.join(d.name for d in run_dirs)}",
        "",
        f"**{ok} / {total} réponses réussies ({ok / total:.0%})** · **{always} / {len(per_q)} questions réussies à "
        f"chaque campagne** · coût total {cost:.2f} $",
        "",
        "| Question | Catégorie | Réussites | Critères manqués (nombre de fois) | Coût moyen $ | Tours moyens |",
        "|---|---|---|---|---|---|",
    ]
    for qid in sorted(per_q, key=lambda q: (all(r["reussi"] for r in per_q[q]), q)):
        v = per_q[qid]
        fails = Counter(e for r in v for e in r["echecs"])
        mean_cost = sum(r["cout_usd"] or 0 for r in v) / len(v)
        mean_turns = sum(r["tours"] or 0 for r in v) / len(v)
        lines.append(
            f"| {qid} | {cats[qid]} | {sum(r['reussi'] for r in v)} / {len(v)} | "
            f"{'; '.join(f'{e} (×{n})' for e, n in fails.most_common()) or '—'} | {mean_cost:.3f} | {mean_turns:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    text = aggregate(args.runs)
    out = args.out or args.runs[-1].parent / "stabilite.md"
    out.write_text(text, encoding="utf-8")
    print(text.split("\n")[4])
    print(f"rapport : {out}")


if __name__ == "__main__":
    main()
