"""Banc d'essai de l'agent markov-ts : pose les questions de questions.toml à Claude (claude -p), branché sur
le seul serveur markov-ts, enregistre les transcriptions et les corrige (grade.py).

Usage :
    .venv/bin/python evals/run_evals.py                     # toutes les questions
    .venv/bin/python evals/run_evals.py --only Q25 Q41      # quelques questions
    .venv/bin/python evals/run_evals.py --model opus --jobs 2

Prérequis : `claude` installé et connecté (`claude auth status`). Chaque question consomme des tokens de votre
compte ; --budget plafonne le coût de chacune.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from grade import grade_dir, load_questions  # noqa: E402


def server_command() -> str:
    exe = ROOT / ".venv" / "bin" / "markov-ts"
    return str(exe) if exe.exists() else (shutil.which("markov-ts") or "markov-ts")


def run_one(q: dict, run_dir: Path, mcp_cfg: Path, args: argparse.Namespace) -> tuple[str, float, int]:
    prompt = q["question"].replace("{data}", str(HERE / "data"))
    out = run_dir / "transcripts" / f"{q['id']}.jsonl"
    err = run_dir / "transcripts" / f"{q['id']}.stderr"
    workdir = Path(tempfile.mkdtemp(prefix=f"markovts_{q['id']}_"))  # dossier vide : aucun CLAUDE.md de projet…
    if args.claude_md:  # … sauf si l'on teste celui que les README recommandent
        shutil.copy(args.claude_md, workdir / "CLAUDE.md")
    cmd = [
        "claude", "-p", prompt,
        "--mcp-config", str(mcp_cfg), "--strict-mcp-config",
        "--allowedTools", "mcp__markov-ts",
        "--permission-mode", "dontAsk",
        "--max-budget-usd", str(args.budget),
        "--no-session-persistence",
        "--output-format", "stream-json", "--verbose",
    ]
    if args.model:
        cmd += ["--model", args.model]
    # Le serveur importe les quatre bibliothèques (3 à 4 s au repos) : sous la charge de plusieurs campagnes, le
    # délai de connexion MCP par défaut de Claude Code est dépassé et le serveur est déclaré « failed ».
    env = {**os.environ, "MCP_TIMEOUT": os.environ.get("MCP_TIMEOUT", "120000")}
    t0 = time.time()
    with out.open("w") as fo, err.open("w") as fe:
        try:
            rc = subprocess.run(cmd, cwd=workdir, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, timeout=args.timeout,
                                env=env).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    shutil.rmtree(workdir, ignore_errors=True)
    return q["id"], time.time() - t0, rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=HERE / "questions.toml",
                    help="fichier de questions (défaut evals/questions.toml ; evals/questions_en.toml : jeu anglais)")
    ap.add_argument("--only", nargs="*", help="identifiants des questions à poser")
    ap.add_argument("--model", help="modèle (alias claude : sonnet, opus…) ; défaut : celui de claude")
    ap.add_argument("--jobs", type=int, default=3, help="questions en parallèle (défaut 3)")
    ap.add_argument("--budget", type=float, default=0.75, help="plafond de coût par question, en $ (défaut 0.75)")
    ap.add_argument("--timeout", type=int, default=900, help="délai maximal par question, en s (défaut 900)")
    ap.add_argument("--claude-md", type=Path,
                    help="CLAUDE.md à placer dans le dossier de travail de chaque question (défaut : aucun)")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    if args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]
        if not questions:
            sys.exit("Aucune question ne correspond à --only.")
    run_dir = HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    (run_dir / "transcripts").mkdir(parents=True)
    shutil.copy(args.questions, run_dir / "questions.toml")  # la correction relit le jeu de la campagne
    if args.claude_md:
        shutil.copy(args.claude_md, run_dir / "CLAUDE.md")
    mcp_cfg = run_dir / "mcp.json"
    mcp_cfg.write_text(json.dumps({"mcpServers": {"markov-ts": {
        "type": "stdio", "command": server_command(), "args": [],
        "env": {"MARKOV_TS_OUTPUT": str(run_dir / "outputs")},
    }}}, indent=2))
    print(f"{len(questions)} question(s) → {run_dir}")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_one, q, run_dir, mcp_cfg, args) for q in questions]
        for f in as_completed(futs):
            qid, dt, rc = f.result()
            print(f"  {qid:10s} {dt:6.1f} s  code {rc}", flush=True)
    results = grade_dir(run_dir)
    n_ok = sum(r["reussi"] for r in results)
    cost = sum(r["cout_usd"] or 0 for r in results)
    print(f"\n{n_ok} / {len(results)} réussies · coût {cost:.2f} $ · rapport : {run_dir / 'rapport.md'}")
    if results and all(any("authenticat" in e for e in r["echecs"]) for r in results):
        print("\n⚠ Aucune question n'a pu être posée : claude n'est pas authentifié. Lancez `claude auth login` "
              "(ou `claude` puis /login) dans un terminal, puis relancez.")


if __name__ == "__main__":
    main()
