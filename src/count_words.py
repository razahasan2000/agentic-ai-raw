#!/usr/bin/env python3
"""Word counts for IJMI limits: abstract <=300, main body <=3000. Read-only."""
import re
import sys

TEX = r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package\paper\main.tex'
src = open(TEX, 'r', encoding='utf-8').read()


def strip_latex(t):
    t = re.sub(r'(?m)(?<!\\)%.*$', '', t)                             # comments (not \%)
    for env in ('table', 'figure', 'algorithm', 'algorithmic', 'equation',
                'align', 'tabular', 'thebibliography', 'keyword'):
        t = re.sub(r'\\begin\{%s\}.*?\\end\{%s\}' % (env, env), ' ', t, flags=re.S)
    t = re.sub(r'\\(cite|ref|eqref|label|bibliography|bibliographystyle|includegraphics|externaldocument)\{[^}]*\}', ' ', t)
    t = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?', ' ', t)                 # \command[opt]
    t = re.sub(r'[{}~$&^_]', ' ', t)
    return t


m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', src, flags=re.S)
abstract = m.group(1) if m else ''

body_m = re.search(r'\\section\{Introduction\}(.*?)\\bibliographystyle', src, flags=re.S)
body = body_m.group(1) if body_m else ''

# structured-abstract headings (Background/Objective/...) should not inflate counts
abstract_clean = re.sub(r'\\textbf\{[^}]*\}\s*:?|\\section\*?\{[^}]*\}', ' ', strip_latex(abstract))
body_clean = strip_latex(body)

na = len(abstract_clean.split())
nb = len(body_clean.split())
print('abstract words: %d (limit 300) -> %s' % (na, 'OK' if na <= 300 else 'OVER'))
print('body words    : %d (limit 3000) -> %s' % (nb, 'OK' if nb <= 3000 else 'OVER'))
sys.exit(0)
