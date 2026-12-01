"""Construit le corpus de documents de recherche : LaTeX → Markdown, une page par section.

Usage : python -m markov_ts.documents.build [--sources corpus_sources.toml] [--out corpus]

Pour chaque document : les \\input sont développés, les commentaires retirés, le corps est découpé en sections
(\\section), chaque section est convertie par pandoc avec le préambule (macros). Les renvois (\\ref, \\eqref) et
les citations sont numérotés d'après les fichiers .aux et .bbl de la dernière compilation ; la bibliographie
devient une section à part. Les figures ne gardent que leur légende.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tomllib
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def expand_inputs(path: Path, base: Path, depth: int = 0) -> str:
    tex = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
    if depth > 10:
        return tex

    def sub(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        p = (base / name).resolve()
        if p.suffix != ".tex":
            p = p.with_name(p.name + ".tex") if not p.exists() else p
        return expand_inputs(p, base, depth + 1) if p.exists() else ""

    return re.sub(r"\\(?:input|include)\{([^}]+)\}", sub, tex)


MAX_SECTION = 20_000  # au-delà, une section est découpée en sous-sections
FRONT_MATTER_CMDS = ("thanks", "author", "title", "IEEEauthorblockN", "IEEEauthorblockA", "markboth", "date")
MACRO_CMDS = ("\\newcommand", "\\renewcommand", "\\providecommand", "\\DeclareMathOperator", "\\newtheorem", "\\def")
NOTE_ENVS = r"remarque\w*|todo\w*|note\w*|comment"
NOTE_CMDS = ("decide", "todo", "TODO", "note", "sd", "cf", "zb", "fl", "wp")


def _group_end(tex: str, i: int) -> int:
    """Indice qui suit le groupe {…} ou […] commençant en tex[i] (accolades équilibrées)."""
    open_, close = tex[i], "}" if tex[i] == "{" else "]"
    depth = 0
    for j in range(i, len(tex)):
        c = tex[j]
        if c == "\\":
            continue
        if c == open_ and tex[j - 1] != "\\":
            depth += 1
        elif c == close and tex[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(tex)


def macro_definitions(preamble: str) -> str:
    """Seules les définitions de macros et de théorèmes du préambule (pandoc ignore ou rejette le reste)."""
    out = []
    for m in re.finditer("|".join(re.escape(c) for c in MACRO_CMDS) + r"\*?", preamble):
        i = m.end()
        while i < len(preamble) and preamble[i] in " \t":
            i += 1
        if m.group(0).startswith("\\def"):
            j = preamble.find("{", i)
            if j < 0:
                continue
            end = _group_end(preamble, j)
        else:
            end = i
            n_groups = 0
            while end < len(preamble) and preamble[end] in "{[" and n_groups < 4:
                end = _group_end(preamble, end)
                n_groups += 1
                while end < len(preamble) and preamble[end] in " \t":
                    end += 1
        if "#1}" in preamble[m.start():end] and "newtcolorbox" in preamble[m.start():end]:
            continue
        out.append(preamble[m.start():end])
    return "\n".join(out)


def drop_notes(body: str) -> str:
    """Retire les annotations entre auteurs (boîtes « remarqueX », \\decide{…}, \\todo{…})."""
    body = re.sub(r"\\begin\{(" + NOTE_ENVS + r")\}.*?\\end\{\1\}", "", body, flags=re.DOTALL)
    for cmd in NOTE_CMDS:
        while (m := re.search(r"\\" + cmd + r"\s*(?=\{)", body)):
            body = body[:m.start()] + body[_group_end(body, m.end()):]
    return body


def normalize_front_matter(body: str) -> str:
    """Garde le résumé (et les mots-clés), retire auteurs, adresses et e-mails ; normalise les annexes IEEEtran."""
    for cmd in FRONT_MATTER_CMDS:
        while (m := re.search(r"\\" + cmd + r"\s*(?=\{)", body)):
            body = body[:m.start()] + body[_group_end(body, m.end()):]
    body = re.sub(r"\\begin\{abstract\}", r"\\section*{Abstract}", body).replace("\\end{abstract}", "")
    body = re.sub(r"\\begin\{IEEEkeywords\}", r"\\textbf{Keywords:} ", body).replace("\\end{IEEEkeywords}", "")

    def appendix(m: re.Match[str]) -> str:
        j = m.end()
        if j < len(body) and body[j] == "[":
            title = body[j + 1:_group_end(body, j) - 1]
            return "\\section*{Appendix: " + title + "}" + "\x00" + str(_group_end(body, j) - j)
        return ""

    out, i = [], 0
    for m in re.finditer(r"\\appendix\b|\\appendices\b", body):
        out.append(body[i:m.start()])
        rep = appendix(m)
        if "\x00" in rep:
            text, skip = rep.split("\x00")
            out.append(text)
            i = m.end() + int(skip)
        else:
            i = m.end()
    out.append(body[i:])
    return "".join(out)


def split_sections(body: str) -> list[str]:
    """Découpe par \\section ; une section trop longue est redécoupée par \\subsection (le titre de la
    section est rappelé en tête de chaque morceau)."""
    out = []
    for part in re.split(r"(?=\\section\*?\{)", body):
        if len(part) <= MAX_SECTION:
            out.append(part)
            continue
        subs = re.split(r"(?=\\subsection\*?\{)", part)
        head = re.match(r"\\section\*?\{", subs[0])
        title = subs[0][head.end():_group_end(subs[0], head.end() - 1) - 1] if head else ""
        out.append(subs[0])
        prefix = "\\section{" + (title + " — " if title else "")
        for sub in subs[1:]:
            k = re.match(r"\\subsection\*?\{", sub).end()
            out.append(prefix + sub[k:])
    return out


def read_labels(aux: Path) -> dict[str, str]:
    if not aux.exists():
        return {}
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux.read_text(encoding="utf-8", errors="replace")):
        out[m.group(1)] = m.group(2)
    return out


def pandoc(tex: str) -> str:
    r = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none", "--mathjax"], input=tex, capture_output=True,
                       text=True, check=True)
    return r.stdout


def clean(md: str, labels: dict[str, str], cites: dict[str, int]) -> str:
    def ref(m: re.Match[str]) -> str:
        kind, key = m.group(1), m.group(2)
        num = labels.get(key, key)
        return f"({num})" if kind == "eqref" else num

    md = re.sub(r'<a href="#[^"]*" data-reference-type="(\w+)" data-reference="([^"]+)">[^<]*</a>', ref, md)

    def statement(m: re.Match[str]) -> str:  # numéro d'un énoncé étiqueté : celui du document compilé (.aux)
        key, name, num = m.group(1), m.group(2), m.group(3)
        return f'{m.group(0)[:m.start(2) - m.start(0)]}{name} {labels.get(key, num)}**'

    md = re.sub(r'<div id="([^"]+)" class="[^"]*">\s*\*\*(\w+) ([\w.]+)\*\*', statement, md)
    # Énoncé sans étiquette dans un document numéroté par section (II.1, 2.3…) : pandoc ne peut pas connaître
    # son numéro ; mieux vaut aucun numéro qu'un faux.
    if any(re.fullmatch(r"[A-Z0-9]+\.\d+", v) for v in labels.values()):
        md = re.sub(r'(<div class="[^"]*">\s*\*\*\w+) \d+\*\*', r"\1**", md)
    md = re.sub(r"\$`([^`]*)`\$", r"$\1$", md)
    md = re.sub(r"``` math\n(.*?)\n```", lambda m: "$$\n" + m.group(1).strip() + "\n$$", md, flags=re.DOTALL)
    md = re.sub(r"!\[([^\]]*)\]\([^)]*\)", lambda m: f"*[Figure — {m.group(1)}]*" if m.group(1) else "", md)
    md = re.sub(r"</?div[^>]*>", "", md)
    md = re.sub(r"\\label\{([^}]+)\}", lambda m: f"\\tag{{{labels[m.group(1)]}}}" if m.group(1) in labels else "", md)
    while (m := re.search(r"\\ensuremath\{", md)):
        end = _group_end(md, m.end() - 1)
        md = md[:m.start()] + md[m.end():end - 1] + md[end:]
    md = re.sub(r"^\[\^\d+\]:.*e-mail.*$", "", md, flags=re.MULTILINE)
    md = re.sub(r"<span[^>]*>(.*?)</span>", r"\1", md)

    def cite(m: re.Match[str]) -> str:
        keys = [k.strip().lstrip("@") for k in re.split(r";\s*", m.group(1))]
        return "[" + ", ".join(str(cites.get(k, k)) for k in keys) + "]"

    md = re.sub(r"\[(@[^\]]+)\]", cite, md)
    md = re.sub(r"(?<![\w\[])@([A-Za-z][\w:-]*)", lambda m: f"[{cites.get(m.group(1), m.group(1))}]", md)
    return re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"


def bibliography(bbl: Path, preamble: str) -> tuple[dict[str, int], str]:
    if not bbl.exists():
        return {}, ""
    text = bbl.read_text(encoding="utf-8", errors="replace")
    items = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", text)
    keys, lines = {}, ["# Références", ""]
    for i in range(1, len(items), 2):
        n = len(keys) + 1
        keys[items[i]] = n
        body = re.sub(r"\\end\{thebibliography\}.*", "", items[i + 1], flags=re.DOTALL)
        try:
            entry = pandoc(preamble + "\n\\begin{document}\n" + body + "\n\\end{document}").strip()
        except subprocess.CalledProcessError:
            entry = re.sub(r"\s+", " ", body).strip()
        entry = re.sub(r"\s+", " ", entry)
        lines.append(f"[{n}] {entry}")
        lines.append("")
    return keys, "\n".join(lines)


def slug(title: str) -> str:
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:50] or "section"


def build_document(doc: dict, base: Path, out: Path) -> dict:
    main = base / doc["source"]
    full = expand_inputs(main, main.parent)
    pre, _, body = full.partition("\\begin{document}")
    body = normalize_front_matter(drop_notes(body.split("\\end{document}")[0]))
    preamble = macro_definitions(pre)
    labels = read_labels(main.with_suffix(".aux"))
    cites, refs_md = bibliography(main.with_suffix(".bbl"), preamble)
    body = re.sub(r"\\(maketitle|tableofcontents|bibliographystyle\{[^}]*\}|bibliography\{[^}]*\}|IEEEpeerreviewmaketitle)", "", body)
    body = re.sub(r"\\appendix\b", "", body)
    parts = split_sections(body)
    doc_dir = out / doc["id"]
    if doc_dir.exists():
        shutil.rmtree(doc_dir)
    doc_dir.mkdir(parents=True)
    sections = []
    # Une seule conversion pour tout le document : la numérotation des énoncés (définitions, propositions…)
    # suit alors celle du document, au lieu de repartir de 1 à chaque section.
    md_all = clean(pandoc(preamble + "\n\\begin{document}\n" + "\n".join(parts) + "\n\\end{document}"), labels, cites)
    for i, md in enumerate(re.split(r"(?m)^(?=# )", md_all)):
        md = md.strip() + "\n"
        m = re.match(r"#\s+(.+)", md)
        if m is None and len(md.strip()) < 120:  # restes de la page de titre, sans intitulé
            continue
        title = m.group(1).strip() if m else ("Résumé" if i == 0 else f"Partie {i}")
        num = len(sections)
        sid = f"{num:02d}-{slug(title)}"
        (doc_dir / f"{sid}.md").write_text(md, encoding="utf-8")
        sections.append({"id": sid, "titre": title, "caracteres": len(md)})
    if refs_md:
        sid = f"{len(sections):02d}-references"
        (doc_dir / f"{sid}.md").write_text(clean(refs_md, labels, cites), encoding="utf-8")
        sections.append({"id": sid, "titre": "Références", "caracteres": len(refs_md)})
    meta = {k: doc[k] for k in ("id", "titre", "auteurs", "statut", "bibliotheque")} | {
        "source": doc["source"], "sections": sections}
    (doc_dir / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, default=REPO / "corpus_sources.toml")
    ap.add_argument("--out", type=Path, default=REPO / "corpus")
    args = ap.parse_args()
    if shutil.which("pandoc") is None:
        raise SystemExit("pandoc est requis (brew install pandoc).")
    if not args.sources.exists():
        raise SystemExit(f"{args.sources} introuvable : copier corpus_sources.example.toml et y lister vos documents.")
    cfg = tomllib.loads(args.sources.read_text(encoding="utf-8"))
    base = (args.sources.parent / cfg.get("base", "..")).resolve()
    for doc in cfg["document"]:
        meta = build_document(doc, base, args.out)
        print(f"{meta['id']:28s} {len(meta['sections']):3d} sections  ({sum(s['caracteres'] for s in meta['sections']):,} caractères)")


if __name__ == "__main__":
    main()
