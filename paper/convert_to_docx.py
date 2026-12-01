#!/usr/bin/env python3
"""
Convert LaTeX main.tex and supplementary.tex to Word documents (.docx)
"""
import re
import os
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def clean_latex(text):
    """Remove LaTeX commands and convert to plain text where possible."""
    # Remove document class and preamble stuff
    text = re.sub(r'\\documentclass.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\usepackage.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\geometry.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\hypersetup.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\externaldocument.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\theoremstyle.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\newtheorem.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\renewcommand.*?\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\title\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\author\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\date\{.*?\}', '', text, flags=re.DOTALL)
    text = re.sub(r'\\begin\{document\}', '', text)
    text = re.sub(r'\\end\{document\}', '', text)
    text = re.sub(r'\\maketitle', '', text)
    text = re.sub(r'\\tableofcontents', '', text)
    
    # Remove sectioning commands but keep content
    text = re.sub(r'\\section\*?\{', '## SECTION: ', text)
    text = re.sub(r'\}', '', text)  # Close braces from section
    text = re.sub(r'\\subsection\*?\{', '### SUBSECTION: ', text)
    text = re.sub(r'\\subsubsection\*?\{', '#### SUBSUBSECTION: ', text)
    
    # Handle labels and references - keep label text
    text = re.sub(r'\\label\{[^}]*\}', '', text)
    text = re.sub(r'\\ref\{[^}]*\}', '[ref]', text)
    text = re.sub(r'\\eqref\{[^}]*\}', '[eqref]', text)
    text = re.sub(r'\\cite\{[^}]*\}', '[cite]', text)
    
    # Handle math mode - convert to readable text
    # Display math
    text = re.sub(r'\\begin\{equation\*?\}', '\n[EQUATION]\n', text)
    text = re.sub(r'\\end\{equation\*?\}', '\n[/EQUATION]\n', text)
    text = re.sub(r'\\begin\{aligned\}', '\n[ALIGNED]\n', text)
    text = re.sub(r'\\end\{aligned\}', '\n[/ALIGNED]\n', text)
    text = re.sub(r'\\begin\{align\*?\}', '\n[ALIGN]\n', text)
    text = re.sub(r'\\end\{align\*?\}', '\n[/ALIGN]\n', text)
    text = re.sub(r'\\begin\{itemize\}', '\n[ITEMIZE]\n', text)
    text = re.sub(r'\\end\{itemize\}', '\n[/ITEMIZE]\n', text)
    text = re.sub(r'\\begin\{enumerate\}', '\n[ENUMERATE]\n', text)
    text = re.sub(r'\\end\{enumerate\}', '\n[/ENUMERATE]\n', text)
    text = re.sub(r'\\begin\{tabular\}.*?\{', '\n[TABLE]\n', text)
    text = re.sub(r'\\end\{tabular\}', '\n[/TABLE]\n', text)
    text = re.sub(r'\\begin\{figure\}[^\n]*', '\n[FIGURE]\n', text)
    text = re.sub(r'\\end\{figure\}', '\n[/FIGURE]\n', text)
    text = re.sub(r'\\begin\{theorem\}[^\n]*', '\n[THEOREM]\n', text)
    text = re.sub(r'\\end\{theorem\}', '\n[/THEOREM]\n', text)
    text = re.sub(r'\\begin\{proof\}', '\n[PROOF]\n', text)
    text = re.sub(r'\\end\{proof\}', '\n[/PROOF]\n', text)
    text = re.sub(r'\\begin\{algorithmic\}[^\n]*', '\n[ALGORITHMIC]\n', text)
    text = re.sub(r'\\end\{algorithmic\}', '\n[/ALGORITHMIC]\n', text)
    text = re.sub(r'\\begin\{verbatim\}', '\n[VERBATIM]\n', text)
    text = re.sub(r'\\end\{verbatim\}', '\n[/VERBATIM]\n', text)
    text = re.sub(r'\\begin{itemize}', '\n[ITEMIZE]\n', text)
    text = re.sub(r'\\end\{itemize\}', '\n[/ITEMIZE]\n', text)
    
    # Handle inline math - convert common patterns
    # Replace \\ with line break
    text = re.sub(r'\\\\', '\n', text)
    
    # Replace common math symbols
    replacements = {
        r'\alpha': 'α', r'\beta': 'β', r'\gamma': 'γ', r'\delta': 'δ',
        r'\epsilon': 'ε', r'\zeta': 'ζ', r'\eta': 'η', r'\theta': 'θ',
        r'\iota': 'ι', r'\kappa': 'κ', r'\lambda': 'λ', r'\mu': 'μ',
        r'\nu': 'ν', r'\xi': 'ξ', r'\pi': 'π', r'\rho': 'ρ',
        r'\sigma': 'σ', r'\tau': 'τ', r'\upsilon': 'υ', r'\phi': 'φ',
        r'\chi': 'χ', r'\psi': 'ψ', r'\omega': 'ω',
        r'\Gamma': 'Γ', r'\Delta': 'Δ', r'\Theta': 'Θ', r'\Lambda': 'Λ',
        r'\Xi': 'Ξ', r'\Pi': 'Π', r'\Sigma': 'Σ', r'\Phi': 'Φ',
        r'\Psi': 'Ψ', r'\Omega': 'Ω',
        r'\infty': '∞', r'\nabla': '∇', r'\partial': '∂',
        r'\in': '∈', r'\notin': '∉', r'\subset': '⊂', r'\supset': '⊃',
        r'\subseteq': '⊆', r'\supseteq': '⊇', r'\cap': '∩', r'\cup': '∪',
        r'\setminus': '\\', r'\wedge': '∧', r'\vee': '∨',
        r'\land': '∧', r'\lor': '∨', r'\neg': '¬', r'\implies': '⇒',
        r'\implies': '⇒', r'\iff': '⇔', r'\equiv': '≡', r'\approx': '≈',
        r'\simeq': '≃', r'\cong': '≅', r'\neq': '≠', r'\leq': '≤',
        r'\geq': '≥', r'\ll': '≪', r'\gg': '≫', r'\pm': '±', r'\mp': '∓',
        r'\times': '×', r'\div': '÷', r'\cdot': '·', r'\circ': '∘',
        r'\bullet': '•', r'\cdotp': '·', r'\ast': '*',
        r'\sum': '∑', r'\prod': '∏', r'\int': '∫', r'\oint': '∮',
        r'\iint': '∬', r'\iiint': '∭', r'\oint': '∮',
        r'\lim': 'lim', r'\sup': 'sup', r'\inf': 'inf', r'\max': 'max',
        r'\min': 'min', r'\exp': 'exp', r'\log': 'log', r'\ln': 'ln',
        r'\sin': 'sin', r'\cos': 'cos', r'\tan': 'tan', r'\cot': 'cot',
        r'\sec': 'sec', r'\csc': 'csc', r'\arcsin': 'arcsin',
        r'\arccos': 'arccos', r'\arctan': 'arctan', r'\sinh': 'sinh',
        r'\cosh': 'cosh', r'\tanh': 'tanh',
        r'\mathbf': '', r'\mathrm': '', r'\mathit': '', r'\mathsf': '',
        r'\mathtt': '', r'\mathbb': '', r'\mathcal': '', r'\mathfrak': '',
        r'\mathbbm': '', r'\Bbb': '', r'\frak': '',
        r'\hat': '^', r'\check': 'ˇ', r'\breve': '˘', r'\acute': '´',
        r'\grave': '`', r'\tilde': '~', r'\bar': '¯', r'\dot': '˙',
        r'\ddot': '¨', r'\vec': '→', r'\overrightarrow': '→',
        r'\overleftarrow': '←', r'\overleftrightarrow': '↔',
        r'\underline': '_', r'\overline': '¯', r'\overbrace': '{',
        r'\underbrace': '}',
        r'\frac': '/', r'\dfrac': '/', r'\binom': '(', r'\sqrt': '√',
        r'\sqrt[3]{': '∛', r'\sqrt[4]{': '∜',
        r'\left': '', r'\right': '', r'\bigl': '', r'\bigr': '',
        r'\Bigl': '', r'\Bigr': '', r'\biggl': '', r'\biggr': '',
        r'\Bigg': '', r'\Bigg': '', r'\\': '\n',
        r'\:': ' ', r'\;': ' ', r'\quad': '   ', r'\qquad': '      ',
        r'\hspace': ' ', r'\vspace': ' ', r'\noindent': '',
        r'\emph': '', r'\emph': '', r'\textbf': '', r'\textit': '',
        r'\textrm': '', r'\textsf': '', r'\texttt': '',
        r'\textbf': '', r'\textit': '', r'\textrm': '', r'\textsf': '',
        r'\textbf': '', r'\textit': '', r'\textrm': '', r'\textsf': '',
        r'\textbf': '', r'\textit': '', r'\textrm': '', r'\textsf': '',
    }
    
    for latex_cmd, replacement in replacements.items():
        text = text.replace(latex_cmd, replacement)
    
    # Remove remaining backslash commands
    text = re.sub(r'\\[a-zA-Z]+\*?', '', text)
    
    # Clean up braces
    text = text.replace('{', '').replace('}', '')
    
    # Clean up extra whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    
    return text.strip()

def add_heading(doc, text, level):
    """Add a heading to the document."""
    heading = doc.add_heading(text, level=level)
    return heading

def add_paragraph(doc, text, style=None, bold=False, italic=False, align=None):
    """Add a paragraph to the document."""
    p = doc.add_paragraph()
    if style:
        p.style = doc.styles[style]
    if bold:
        for run in p.runs:
            run.bold = True
    if italic:
        for run in p.runs:
            run.italic = True
    if align == 'center':
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == 'right':
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    elif align == 'justify':
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(text)
    return p

def add_image(doc, path, width_inches=6.0):
    """Add an image to the document."""
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width_inches))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        doc.add_paragraph(f"[Image not found: {path}]")

def convert_latex_to_docx(latex_path, docx_path, images_dir=None):
    """Convert a LaTeX file to a Word document."""
    doc = Document()
    
    # Set default font
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(11)
    
    with open(latex_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract title
    title_match = re.search(r'\\title\{(.+?)\}', content, flags=re.DOTALL)
    if title_match:
        title = title_match.group(1).strip()
        doc.add_heading(title, level=0)
    
    # Extract author
    author_match = re.search(r'\\author\{(.+?)\}', content)
    if author_match:
        doc.add_paragraph(author_match.group(1)).alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Split content into sections
    # First, split by section commands
    sections = re.split(r'\\section\*?\{', content)
    
    # First section is everything before first \section
    if sections:
        first_section = sections[0]
        # Extract abstract
        abstract_match = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', first_section, flags=re.DOTALL)
        if abstract_match:
            abstract_text = clean_latex(abstract_match.group(1))
            doc.add_heading('Abstract', level=1)
            p = doc.add_paragraph(abstract_text)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        
        # Extract keywords
        keywords_match = re.search(r'\\textbf\{Keywords:\}(.*)', first_section)
        if keywords_match:
            keywords_text = keywords_match.group(1).strip()
            p = doc.add_paragraph()
            p.add_run('Keywords: ').bold = True
            p.add_run(keywords_text)
    
    # Process each section
    for section_content in sections[1:]:
        # Get section title
        title_match = re.match(r'([^}]*)\}', section_content)
        if title_match:
            section_title = title_match.group(1).strip()
            doc.add_heading(section_title, level=1)
        
        # Split by subsection
        subsections = re.split(r'\\subsection\*?\{', section_content)
        
        # First subsection content (before first \subsection)
        if subsections:
            first_sub = subsections[0]
            # Process content before first subsection
            content_text = clean_latex(first_sub)
            if content_text.strip():
                p = doc.add_paragraph(content_text)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        
        # Process each subsection
        for sub_content in subsections[1:]:
            sub_title_match = re.match(r'([^}]*)\}', sub_content)
            if sub_title_match:
                sub_title = sub_title_match.group(1).strip()
                doc.add_heading(sub_title, level=2)
            
            # Split by subsubsection
            subsubsections = re.split(r'\\subsubsection\*?\{', sub_content)
            
            if subsubsections:
                first_subsub = subsubsections[0]
                content_text = clean_latex(first_subsub)
                if content_text.strip():
                    p = doc.add_paragraph(content_text)
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                
                for subsub_content in subsubsections[1:]:
                    subsub_title_match = re.match(r'([^}]*)\}', subsub_content)
                    if subsub_title_match:
                        subsub_title = subsub_title_match.group(1).strip()
                        doc.add_heading(subsub_title, level=3)
                    
                    # Process content after subsubsection
                    content_text = clean_latex(subsub_content)
                    if content_text.strip():
                        p = doc.add_paragraph(content_text)
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    
    doc.save(docx_path)
    print(f"Saved: {docx_path}")

if __name__ == '__main__':
    base_dir = r'C:\Users\Raza-SEAGUARD\Downloads\Agentic AI\reproducibility_package\paper'
    
    # Convert main.tex
    convert_latex_to_docx(
        os.path.join(base_dir, 'main.tex'),
        os.path.join(base_dir, 'main.docx')
    )
    
    # Convert supplementary.tex
    convert_latex_to_docx(
        os.path.join(base_dir, 'supplementary.tex'),
        os.path.join(base_dir, 'supplementary.docx')
    )
    
    print("Conversion complete!")