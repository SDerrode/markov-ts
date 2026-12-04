"""Correction automatique des réponses de l'agent (transcriptions stream-json de `claude -p`).

Usage : python evals/grade.py <dossier de résultats>   # recorrige sans relancer l'agent
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PREFIX = "mcp__markov-ts__"

SHORTCUTS = {
    "@hypotheses": r"hypoth|suppos|gaussien|stationnai",
    "@citation": r"doi|10\.\d{4,}/|hal-\d|arxiv|CMCSI|MCSI",
}

FIGURE_RE = re.compile(r"!\[[^\]]*\]\([^)\s]+\.png\)")
NUMBER_RE = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def load_questions(path: Path = HERE / "questions.toml") -> list[dict[str, Any]]:
    return tomllib.loads(path.read_text(encoding="utf-8"))["question"]


@dataclass
class Transcript:
    answer: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    cost_usd: float | None = None
    turns: int | None = None
    duration_s: float | None = None
    error: str | None = None
    server_status: str | None = None  # état du serveur markov-ts au démarrage de Claude (« connected »…)


def parse_transcript(path: Path) -> Transcript:
    t = Transcript()
    if not path.exists():
        t.error = "transcription absente"
        return t
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "system" and ev.get("subtype") == "init":
            st = [s.get("status") for s in ev.get("mcp_servers", []) if s.get("name") == "markov-ts"]
            t.server_status = st[0] if st else None
        elif ev.get("type") == "assistant":
            for c in ev.get("message", {}).get("content", []):
                if c.get("type") == "tool_use":
                    t.tool_calls.append((c["name"].removeprefix(PREFIX), c.get("input", {})))
        elif ev.get("type") == "result":
            t.answer = ev.get("result") or ""
            t.cost_usd = ev.get("total_cost_usd")
            t.turns = ev.get("num_turns")
            t.duration_s = (ev.get("duration_ms") or 0) / 1000
            if ev.get("is_error") or ev.get("subtype") != "success":
                t.error = f"{ev.get('subtype')}: {t.answer[:200]}"
    return t


def _numbers(text: str) -> list[float]:
    out = []
    text = text.replace("\u2212", "-").replace("\u2013", "-")  # signe moins typographique
    text = text.translate(ARABIC_DIGITS)  # chiffres arabes-indiens et persans, séparateur décimal arabe
    # séparateur de milliers par espace (« 2 126 », espace fine ou insécable) : on recolle les groupes de 3 chiffres
    text = re.sub(r"(?<![\d.,])(\d{1,3})(?:[ \u00a0\u202f\u2009](\d{3}))+(?![\d])",
                  lambda m: re.sub(r"[ \u00a0\u202f\u2009]", "", m.group(0)), text)
    for m in NUMBER_RE.findall(text):
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def _pattern(p: str) -> str:
    return SHORTCUTS.get(p, p)


ARABIC_DIGITS = str.maketrans({**{chr(0x0660 + i): str(i) for i in range(10)},
                               **{chr(0x06F0 + i): str(i) for i in range(10)}, "\u066b": ".", "\u066c": ""})
ARABIC_MARKS = re.compile(r"[\u064b-\u0652\u0640]")  # voyelles brèves, shadda, soukoun, tatouil
ES_WORDS = re.compile(r"\b(el|los|las|del|es|una|para|con|por|como|pero|según|está|son|este|esta)\b", re.IGNORECASE)
ARABIC = re.compile(r"[\u0600-\u06ff]")
LATIN = re.compile(r"[A-Za-zÀ-ÿ]")
# mots propres au français (« la », « que », « de » sont aussi espagnols et ne comptent pas)
FR_WORDS = re.compile(r"\b(le|les|des|est|une|pour|avec|dans|sur|qui|sont|pas|aux|cette|nous|vous)\b", re.IGNORECASE)
EN_WORDS = re.compile(r"\b(the|is|and|of|with|for|which|that|are|not|this|on)\b", re.IGNORECASE)
# noms de champs français des résultats d'outils, qui ne doivent pas apparaître tels quels dans une réponse anglaise
FR_FIELDS = re.compile(r"\b(moyenne|ecart_type|écart type|graines?|abandons|lisseurs?|resultats|résultats|"
                       r"covariance_indefinie|erreur_cov\w*|erreur_moyenne\w*|mse_sur_graines|figure_legende|"
                       r"comparer_avec|non_couvert|meilleure_approximation|famille)\b", re.IGNORECASE)


def language_checks(text: str, lang: str) -> list[tuple[str, bool]]:
    """Langue de la réponse et absence des champs français des outils (réponses en anglais, espagnol, arabe)."""
    if lang == "fr":
        return []
    prose = re.sub(r"```.*?```|`[^`]*`|\$[^$]*\$|!\[[^\]]*\]\([^)]*\)", " ", text, flags=re.DOTALL)
    fr = len(FR_WORDS.findall(prose))
    if lang == "en":
        n = len(EN_WORDS.findall(prose))
        check = (f"answers in English (en {n} / fr {fr})", n >= 3 * max(fr, 1))
    elif lang == "es":
        n = len(ES_WORDS.findall(prose))
        check = (f"answers in Spanish (es {n} / fr {fr})", n >= 3 * max(fr, 1))
    elif lang == "ar":
        # les sigles (HMM, UPKF…) et les noms d'outils restent en alphabet latin : il suffit que l'arabe domine
        n, latin = len(ARABIC.findall(prose)), len(LATIN.findall(prose))
        check = (f"answers in Arabic (arabic letters {n} / latin {latin})", n >= latin)
    else:
        raise ValueError(f"langue inconnue : {lang!r}")
    leaked = sorted({m.lower() for m in FR_FIELDS.findall(prose)})
    return [check, (f"no French field names in the prose ({', '.join(leaked) or '—'})", not leaked)]


# Markdown bold markers inside a phrase ("ne rejette **pas**") must not hide it from the patterns.
MARKDOWN_BOLD = re.compile(r"\*\*|__")


def _search(p: str, text: str) -> bool:
    text = MARKDOWN_BOLD.sub("", ARABIC_MARKS.sub("", text))
    return re.search(_pattern(p), text, flags=re.IGNORECASE) is not None


def grade(q: dict[str, Any], t: Transcript) -> dict[str, Any]:
    checks: list[tuple[str, bool]] = []
    called = [name for name, _ in t.tool_calls]
    text = t.answer
    if t.error:
        checks.append((f"exécution ({t.error})", False))
    if t.server_status not in (None, "connected"):
        # incident du banc (démarrage trop lent sous charge…), pas une erreur de l'agent : signalé à part
        checks.append((f"serveur markov-ts {t.server_status} au démarrage", False))
    if q.get("tools_any"):
        checks.append((f"outil parmi {q['tools_any']}", any(n in called for n in q["tools_any"])))
    for n in q.get("tools_all", []):
        checks.append((f"outil {n}", n in called))
    for ta in q.get("tool_args", []):
        ok = any(name == ta["tool"] and args.get(ta["key"]) == ta["value"] for name, args in t.tool_calls)
        checks.append((f"{ta['tool']}({ta['key']}={ta['value']})", ok))
    if q.get("numbers"):
        nums = _numbers(text)
        hits = [any(abs(x - n["value"]) <= n["tol"] for x in nums) for n in q["numbers"]]
        if q.get("numbers_mode") == "any":
            checks.append((f"une valeur parmi {[n['value'] for n in q['numbers']]}", any(hits)))
        else:
            for n, h in zip(q["numbers"], hits, strict=True):
                checks.append((f"valeur {n['value']} ± {n['tol']}", h))
    if q.get("figure"):
        checks.append(("montre la figure (![…](….png))", FIGURE_RE.search(text) is not None))
    for p in q.get("contains_all", []):
        checks.append((f"mentionne /{p}/", _search(p, text)))
    if q.get("contains_any"):
        checks.append((f"mentionne l'un de {q['contains_any']}", any(_search(p, text) for p in q["contains_any"])))
    for p in q.get("forbid", []):
        checks.append((f"n'affirme pas /{p}/", not _search(p, text)))
    checks.extend(language_checks(text, q.get("langue", "fr")))
    passed = sum(ok for _, ok in checks)
    return {
        "id": q["id"],
        "categorie": q.get("categorie", ""),
        "reussi": all(ok for _, ok in checks) and bool(checks),
        "score": passed / len(checks) if checks else 0.0,
        "echecs": [name for name, ok in checks if not ok],
        "outils": called,
        "cout_usd": t.cost_usd,
        "tours": t.turns,
        "duree_s": t.duration_s,
    }


def run_questions(run_dir: Path) -> list[dict[str, Any]]:
    """Questions de la campagne : la copie enregistrée dans le dossier, sinon questions.toml."""
    copy = run_dir / "questions.toml"
    return load_questions(copy if copy.exists() else HERE / "questions.toml")


def grade_dir(run_dir: Path) -> list[dict[str, Any]]:
    questions = run_questions(run_dir)
    results = []
    for q in questions:
        tpath = run_dir / "transcripts" / f"{q['id']}.jsonl"
        if tpath.exists():
            results.append(grade(q, parse_transcript(tpath)) | {"answer": parse_transcript(tpath).answer})
    write_report(run_dir, results)
    return results


def _demote(md: str) -> str:
    """Rétrograde les titres d'une réponse pour ne pas casser la structure de reponses.md."""
    return re.sub(r"^(#{1,4}) ", lambda m: "#" * min(len(m.group(1)) + 2, 6) + " ", md, flags=re.MULTILINE)


def write_report(run_dir: Path, results: list[dict[str, Any]]) -> None:
    n_ok = sum(r["reussi"] for r in results)
    cost = sum(r["cout_usd"] or 0 for r in results)
    by_cat: dict[str, list[bool]] = {}
    for r in results:
        by_cat.setdefault(r["categorie"], []).append(r["reussi"])
    lines = [
        f"# Évaluation de l'agent markov-ts — {run_dir.name}",
        "",
        f"**{n_ok} / {len(results)} questions réussies** · coût total {cost:.2f} $",
        "",
        "| Catégorie | Réussies |",
        "|---|---|",
        *[f"| {c} | {sum(v)} / {len(v)} |" for c, v in sorted(by_cat.items())],
        "",
        "| Question | Catégorie | Verdict | Score | Critères manqués | Outils appelés | Tours | Coût $ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['categorie']} | {'✅' if r['reussi'] else '❌'} | {r['score']:.0%} | "
            f"{'; '.join(r['echecs']) or '—'} | {', '.join(dict.fromkeys(r['outils'])) or '—'} | "
            f"{r['tours'] or ''} | {(r['cout_usd'] or 0):.3f} |"
        )
    (run_dir / "rapport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    answers = [f"# Réponses de l'agent — {run_dir.name}\n"]
    qtext = {q["id"]: q["question"] for q in run_questions(run_dir)}
    for r in results:
        answers += [f"## {r['id']} — {'réussie' if r['reussi'] else 'échouée'}", "", f"> {qtext.get(r['id'], '')}", "",
                    _demote(r.get("answer", "")), ""]
    (run_dir / "reponses.md").write_text("\n".join(answers), encoding="utf-8")
    (run_dir / "resultats.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "answer"} for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    res = grade_dir(Path(sys.argv[1]))
    print(f"{sum(r['reussi'] for r in res)} / {len(res)} réussies — rapport : {Path(sys.argv[1]) / 'rapport.md'}")
