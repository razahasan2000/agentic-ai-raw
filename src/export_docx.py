#!/usr/bin/env python3
"""
Export paper/main.tex + paper/supplementary.tex to native .docx for submission.

Pipeline (NO pdf2docx):
  1. Pre-process LaTeX: resolve \\ref/\\eqref from .aux, \\cite from .bbl order,
     unwrap \\resizebox, convert algorithm envs to bordered tables, swap figure
     files to 300-DPI PNGs in submission_package/submission_figures, inline the
     compiled .bbl as the References section.
  2. Pandoc (-f latex -t docx): native OMML equations, native tables.
  3. python-docx post-pass: borders on every table.
  4. Verify: no raw LaTeX tokens, tables/images present.
  5. Roundtrip: soffice (OpenOffice) docx -> verification PDF.

Read-only with respect to results/.
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package')
PAPER = REPO / 'paper'
PKG = REPO / 'submission_package'
FIGS = PKG / 'submission_figures'
PANDOC = r'C:\Program Files\Pandoc\pandoc.exe'
SOFFICE = r'C:\Program Files (x86)\OpenOffice 4\program\soffice.exe'

PKG.mkdir(parents=True, exist_ok=True)


# ── reference resolution ────────────────────────────────────────────────────
def parse_aux(aux_path):
    """label -> printed number (first brace group of \\newlabel)."""
    refs = {}
    if not aux_path.exists():
        return refs
    txt = aux_path.read_text(encoding='utf-8', errors='replace')
    for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^{}]*)\}', txt):
        refs[m.group(1)] = m.group(2)
    return refs


def parse_bbl_keys(bbl_path):
    keys = []
    if not bbl_path.exists():
        return keys
    txt = bbl_path.read_text(encoding='utf-8', errors='replace')
    keys = re.findall(r'\\bibitem\{([^}]+)\}', txt)
    return keys


def resolve_refs(tex, main_refs, supp_refs, bbl_keys):
    cite_num = {k: i + 1 for i, k in enumerate(bbl_keys)}

    def sub_ref(m):
        name = m.group(1)
        if name.startswith('supp-'):
            base = name[len('supp-'):]
            if base in supp_refs:
                num = supp_refs[base]
                # supplementary sections print as plain numbers; call them S<n>
                return 'S' + num if not num.startswith('S') else num
            return 'S?'
        if name in main_refs:
            return main_refs[name]
        return '?'

    def sub_cite(m):
        keys = [k.strip() for k in m.group(1).split(',')]
        nums = [str(cite_num.get(k, '?')) for k in keys]
        return '[' + ', '.join(nums) + ']'

    tex = re.sub(r'\\(?:ref|eqref|autoref)\{([^}]+)\}', sub_ref, tex)
    tex = re.sub(r'\\cite[tp]?\*?\{([^}]+)\}', sub_cite, tex)
    return tex


# ── algorithm -> bordered table ─────────────────────────────────────────────
def algorithm_line(ln):
    ln = ln.strip()
    if not ln:
        return ''
    ln = re.sub(r'\\Comment\{([^}]*)\}', r'// \1', ln)
    ln = re.sub(r'\\State\s+', '', ln)
    ln = re.sub(r'\\Return\s+', 'return ', ln)
    ln = re.sub(r'\\If\{(.*)\}', r'if \1 then', ln)
    ln = re.sub(r'\\ElsIf\{(.*)\}', r'else if \1 then', ln)
    ln = re.sub(r'\\Else\b', 'else', ln)
    ln = re.sub(r'\\For\{(.*)\}', r'for \1 do', ln)
    ln = re.sub(r'\\While\{(.*)\}', r'while \1 do', ln)
    ln = re.sub(r'\\Function\{([^}]*)\}\{([^}]*)\}', r'function \1(\2):', ln)
    ln = re.sub(r'\\(EndIf|EndFor|EndWhile|EndFunction|EndAlgorithm)\b', '', ln)
    ln = ln.replace('\\textbf', '')
    return ln.strip()


def convert_algorithms(tex, main_refs):
    def repl(m):
        block = m.group(0)
        cm = re.search(r'\\caption\{((?:[^{}]|\{[^{}]*\})*)\}', block, flags=re.S)
        lm = re.search(r'\\label\{([^}]+)\}', block)
        num = main_refs.get(lm.group(1), '') if lm else ''
        am = re.search(r'\\begin\{algorithmic\}\s*(?:\[[^\]]*\])?(.*?)\\end\{algorithmic\}', block, flags=re.S)
        body = am.group(1) if am else block
        lines = [algorithm_line(l) for l in body.split('\n')]
        lines = [l for l in lines if l]
        cap = ('Algorithm %s: %s' % (num, cm.group(1))) if (num and cm) else (cm.group(1) if cm else 'Algorithm')
        rows = ' \\\\\\hline\n'.join(latex_escape_cell(l) for l in lines)
        return ('\\begin{table}[!ht]\n\\centering\\small\n'
                '\\caption{%s}\n'
                '\\begin{tabular}{|p{14.2cm}|}\n\\hline\n%s \\\\\\hline\n'
                '\\end{tabular}\n\\end{table}\n' % (cap, rows))
    tex = re.sub(r'\\begin\{algorithm\}.*?\\end\{algorithm\}', repl, tex, flags=re.S)
    return tex


def latex_escape_cell(s):
    """Escape special chars OUTSIDE $...$ math segments only."""
    parts = re.split(r'(\$[^$]*\$)', s)
    out = []
    for p in parts:
        if p.startswith('$') and p.endswith('$') and len(p) > 1:
            out.append(p)  # math: keep as-is (pandoc renders as OMML)
        else:
            out.append(p.replace('%', '\\%').replace('&', '\\&').replace('_', '\\_'))
    return ''.join(out)


# ── main preprocessing ──────────────────────────────────────────────────────
def preprocess(tex_path, main_refs, supp_refs, bbl_path):
    tex = tex_path.read_text(encoding='utf-8', errors='replace')

    tex = re.sub(r'(?m)(?<!\\)%.*$', '', tex)
    tex = re.sub(r'\\externaldocument(\[[^\]]*\])?\{[^}]*\}\s*\n?', '', tex)
    tex = re.sub(r'\\begin\{keyword\}(.*?)\\end\{keyword\}',
                 r'\\medskip\\noindent\\textbf{Keywords:} \1', tex, flags=re.S)
    tex = re.sub(r'\\resizebox\{[^}]*\}\{[^}]*\}\{', '', tex)          # unwrap (keep closing brace count)
    # the unwrap above removes the opening brace group; balance by removing one '}' before \end{tabular}
    tex = re.sub(r'(\\end\{tabular\})\}', r'\1', tex, count=0)

    tex = convert_algorithms(tex, main_refs)

    # figures: point at 300-DPI PNGs in submission_figures
    def sub_gfx(m):
        path = Path(m.group(2))
        png = FIGS / (path.stem + '.png')
        if png.exists():
            return '\\includegraphics[%s]{%s}' % (m.group(1), str(png).replace('\\', '/'))
        return m.group(0)
    tex = re.sub(r'\\includegraphics\[([^\]]*)\]\{([^}]+)\}', sub_gfx, tex)

    # caption numbering from aux
    def sub_cap(m):
        env_inside = m.group(0)
        return env_inside
    def number_captions(tex, env, word):
        def cap_repl(m):
            block = m.group(0)
            lm = re.search(r'\\label\{([^}]+)\}', block)
            num = main_refs.get(lm.group(1), '') if lm else ''
            if num and '\\caption{' in block:
                prefix = '\\caption{%s %s: ' % (word, num)
                block = re.sub(r'\\caption\{', lambda _m: prefix, block, count=1)
            return block
        return re.sub(r'\\begin\{%s\}.*?\\end\{%s\}' % (env, env), cap_repl, tex, flags=re.S)
    tex = number_captions(tex, 'figure', 'Figure')
    tex = number_captions(tex, 'table', 'Table')

    tex = re.sub(r'\\label\{[^}]*\}', '', tex)
    tex = re.sub(r'\\cite[tp]?\*?', '', tex)  # any leftovers (should be none)

    # inline bibliography from compiled .bbl
    if bbl_path.exists():
        bbl = bbl_path.read_text(encoding='utf-8', errors='replace')
        mb = re.search(r'(\\begin\{thebibliography\}.*\\end\{thebibliography\})', bbl, flags=re.S)
        if mb:
            bbl_block = mb.group(1)
            tex = re.sub(r'\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}',
                         lambda _m: bbl_block, tex)
    tex = re.sub(r'\\bibliographystyle\{[^}]*\}\s*\n?', '', tex)
    tex = re.sub(r'\\bibliography\{[^}]*\}\s*\n?', '', tex)
    return tex


# ── docx post-pass ──────────────────────────────────────────────────────────
def add_table_borders(docx_path):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    doc = Document(str(docx_path))
    for table in doc.tables:
        tbl = table._tbl
        tblPr = tbl.tblPr
        for old in tblPr.findall(qn('w:tblBorders')):
            tblPr.remove(old)
        borders = OxmlElement('w:tblBorders')
        for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            el = OxmlElement('w:' + edge)
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), '4')
            el.set(qn('w:space'), '0')
            el.set(qn('w:color'), '000000')
            borders.append(el)
        tblPr.append(borders)
    doc.save(str(docx_path))
    return len(doc.tables)


# ── verification ────────────────────────────────────────────────────────────
RAW_TOKENS = re.compile(r'\\(?:ref|cite|label|eqref|begin|end|includegraphics|caption|textbf)\b|\?\?')


def verify(docx_path):
    from docx import Document
    doc = Document(str(docx_path))
    ntab = len(doc.tables)
    nimg = 0
    texts = []
    for p in doc.paragraphs:
        texts.append(p.text)
    body = '\n'.join(texts)
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                body += '\n' + cell.text
    bad = sorted(set(RAW_TOKENS.findall(body)))
    nwords = len(body.split())
    print('  tables=%d  words=%d  raw-LaTeX tokens=%s' % (ntab, nwords, bad if bad else 'NONE'))
    return ntab, bad


def convert_one(name):
    tex_path = PAPER / (name + '.tex')
    main_refs = parse_aux(PAPER / (name + '.aux'))
    supp_refs = {} if name == 'supplementary' else parse_aux(PAPER / 'supplementary.aux')
    bbl_keys = parse_bbl_keys(PAPER / (name + '.bbl'))

    tex = preprocess(tex_path, main_refs, supp_refs, PAPER / (name + '.bbl'))
    tmp_tex = PKG / (name + '_for_docx.tex')
    tmp_tex.write_text(tex, encoding='utf-8')

    out_docx = PKG / (name + '.docx')
    cmd = [PANDOC, str(tmp_tex), '-f', 'latex', '-t', 'docx', '-o', str(out_docx),
           '--resource-path', str(FIGS)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print('PANDOC FAILED for %s:\n%s\n%s' % (name, r.stdout[-2000:], r.stderr[-2000:]))
        sys.exit(1)
    ntab = add_table_borders(out_docx)
    print('%s.docx written (borders applied to %d tables)' % (name, ntab))
    verify(out_docx)

    # roundtrip to PDF for visual verification (best-effort; OpenOffice headless is slow)
    pdf_out = PKG / (name + '_roundtrip.pdf')
    produced = PKG / (name + '.pdf')
    if Path(SOFFICE).exists():
        try:
            rr = subprocess.run([SOFFICE, '--headless', '--convert-to', 'pdf',
                                 '--outdir', str(PKG), str(out_docx),
                                 '-env:UserInstallation=file:///C:/Temp/oo_roundtrip'],
                                capture_output=True, text=True, timeout=90)
            produced = PKG / (name + '.pdf')
        except subprocess.TimeoutExpired:
            print('  roundtrip timed out (non-fatal); docx output stands')
            rr = None
        if rr and produced.exists():
            produced.rename(pdf_out)
            print('  roundtrip PDF: %s' % pdf_out.name)
        elif rr:
            print('  roundtrip PDF failed (non-fatal): %s %s' % (rr.stdout[-300:], rr.stderr[-300:]))
    else:
        print('  soffice not found; roundtrip skipped')
    return out_docx


if __name__ == '__main__':
    for name in ('main', 'supplementary'):
        print('== %s ==' % name)
        convert_one(name)
    print('DONE -> submission_package/')
