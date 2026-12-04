# Banc d'essai de l'agent markov-ts

Les tests de `tests/` vérifient que les **outils** calculent juste. Ce banc d'essai vérifie que l'**agent**
répond bien : il choisit le bon outil, donne les bons chiffres, rappelle les hypothèses, cite ses sources et
refuse les questions pièges.

Chaque question de [`questions.toml`](questions.toml) est posée à Claude en mode non interactif (`claude -p`). Claude n'a alors accès qu'au serveur markov-ts. Les
transcriptions sont enregistrées puis corrigées automatiquement par [`grade.py`](grade.py) : outils appelés,
arguments clés, valeurs numériques avec tolérance, mentions obligatoires, formulations interdites et, pour les
outils qui en produisent, présence de la figure dans la réponse (`figure = true`).

Deux jeux complémentaires vérifient l'agent dans d'autres langues : [`questions_en.toml`](questions_en.toml)
(10 questions représentatives, en anglais) et [`questions_intl.toml`](questions_intl.toml) (4 en espagnol,
4 en arabe). Leur critère `langue` vérifie que la réponse est dans la langue de la question et qu'elle ne
recopie pas les noms de champs français des résultats ; les chiffres arabes-indiens et les séparateurs de
milliers par espace sont lus comme des nombres.

Les questions de la catégorie « documents » (QD1, QD2) exigent un corpus local de manuscrits (voir le README,
« Your own research documents ») : sans lui, elles échouent par construction.

```bash
claude auth status                                   # claude doit être connecté
.venv/bin/python evals/make_data.py                  # (re)génère les données et references.json
.venv/bin/python evals/run_evals.py                  # toutes les questions, 3 en parallèle
.venv/bin/python evals/run_evals.py --only Q25 Q41   # quelques questions
.venv/bin/python evals/run_evals.py --model opus     # un autre modèle
.venv/bin/python evals/run_evals.py --questions evals/questions_en.toml     # jeu anglais
.venv/bin/python evals/run_evals.py --questions evals/questions_intl.toml   # espagnol et arabe
.venv/bin/python evals/run_evals.py --claude-md examples/CLAUDE.md       # avec le CLAUDE.md recommandé dans chaque dossier de travail
.venv/bin/python evals/grade.py evals/results/<date> # recorriger sans relancer
.venv/bin/python evals/aggregate.py evals/results/<d1> evals/results/<d2> …   # stabilité sur plusieurs campagnes
```

Chaque campagne écrit dans `evals/results/<date>/` (ignoré par git) :

- `rapport.md` : tableau des verdicts et des critères manqués ;
- `reponses.md` : les réponses complètes de l'agent, à lire pour juger ce que les règles ne voient pas ;
- `resultats.json` et `transcripts/` : les données brutes.

Coût : chaque question consomme des tokens de votre compte. `--budget` plafonne le coût de chacune
(0,75 $ par défaut).

Limite : la correction repose sur des règles (motifs, valeurs). Elle détecte bien un mauvais outil, un chiffre
faux ou un refus absent, mais pas une explication confuse. Lire `reponses.md` reste nécessaire.

## Remarque : ne pas lancer trop de campagnes en parallèle

Les questions de reproduction (QS1, QS2, QT1, Q26) lancent des calculs multiprocessus de plusieurs minutes.
Cinq campagnes simultanées (15 reproductions à la fois) saturent la machine et font dépasser le délai de
900 s ; trois campagnes de `--jobs 3` passent.

Même avec trois campagnes, une question lancée pendant ces calculs peut trouver le serveur non démarré : il
importe les quatre bibliothèques (3 à 4 s au repos, bien plus sur une machine saturée). Le correcteur l'indique
(« serveur markov-ts failed au démarrage ») et `run_evals.py` laisse 120 s au serveur (`MCP_TIMEOUT`, modifiable
dans l'environnement), ce qui ne suffit pas toujours sous la plus forte charge. Rejouer seules les questions concernées (`--only`). N'exécuter aucune commande `uv run`
pendant une campagne : elle peut réinstaller le paquet en mode éditable sous les pieds du serveur.
