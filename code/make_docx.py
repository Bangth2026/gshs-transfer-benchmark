"""Editable DOCX from the compiled LaTeX manuscript (the PDF remains the reference version).
Resolves \\ref and \\cite from main.aux/main.bbl so that numbering matches the PDF, flattens
LaTeX-only table syntax that pandoc cannot read, and uses PNG figures.
Usage: python make_docx.py BUILD_DIR OUT.docx   (BUILD_DIR holds main.tex, main.aux, main.bbl, figures)"""
import re, subprocess, sys
from pathlib import Path

b = Path(sys.argv[1]); out = sys.argv[2]
s = (b / "main.tex").read_text()
aux = (b / "main.aux").read_text(); bbl = (b / "main.bbl").read_text()
labels = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))
keys = re.findall(r"\\bibitem\{([^}]*)\}", bbl); num = {k: i + 1 for i, k in enumerate(keys)}

def cite(m):
    ns = sorted(num[k.strip()] for k in m.group(1).split(","))
    return "[" + "], [".join(str(n) for n in ns) + "]"
s = re.sub(r"\\cite\{([^}]*)\}", cite, s)
s = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "??"), s)
s = s.replace("\\!", "")
s = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", s)
s = re.sub(r"\\TODO\{([^}]*)\}", r"[\1]", s)
s = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\.pdf\}", r"\\includegraphics\1{\2.png}", s)
s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{\\shortstack\[l\]\{([^}]*)\}\}", lambda m: m.group(1).replace("\\\\", " "), s)
s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
s = re.sub(r"\\cmidrule(\([a-z]*\))?\{[^}]*\}", "", s)
s = s.replace("@{}", "")
s = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", s)
s = re.sub(r"\\multicolumn\{(\d+)\}\{@?\{?\}?p\{[^}]*\}@?\{?\}?\}", r"\\multicolumn{\1}{l}", s)

# simple inline math -> plain Unicode text (pandoc writes OMML otherwise, which many editors drop in tables)
SYM = [("\\Delta", "Δ"), ("\\pm", "±"), ("\\le", "≤"), ("\\ge", "≥"), ("^\\dagger", "†"), ("\\dagger", "†"), ("\\times", "×"), ("\\bar y", "ȳ"), ("<", "<"), (">", ">")]
def plain(m):
    t = m.group(1)
    for a, c in SYM: t = t.replace(a, c)
    t = t.replace("-", "−")
    if re.search(r"[\\{}_^\[]", t): return m.group(0)
    return t
s = re.sub(r"(?<!\\)\$([^$]{1,40})\$", plain, s)
s = s.replace("{table*}", "{table}").replace("{figure*}", "{figure}")
# numbered captions so that the DOCX reads like the PDF
tabs = iter(range(1, 100)); figs = iter(range(1, 100))
roman = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
def cap(env):
    def f(m):
        body = m.group(0)
        n = next(tabs) if env == "table" else next(figs)
        lab = f"TABLE {roman[n]}. " if env == "table" else f"Fig. {n}. "
        return body.replace("\\caption{", "\\caption{" + lab, 1)
    return f
s = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", cap("table"), s, flags=re.S)
s = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", cap("figure"), s, flags=re.S)
body = re.split(r"^\\BIBdecl\s*$", bbl, maxsplit=1, flags=re.M)[1].replace("\\end{thebibliography}", "")
for k, n in num.items():
    body = body.replace("\\bibitem{" + k + "}", "\n\n$[" + str(n) + "]$ ")
body = re.sub(r"\\BIBentry\w+", "", body)
s = s.replace("\\bibliographystyle{IEEEtran}", "").replace("\\bibliography{refs}", "\\section*{References}\n" + body)
(b / "main_docx.tex").write_text(s)
subprocess.run(["pandoc", "main_docx.tex", "-o", str(Path(out).resolve())], cwd=b, check=True)
print("written", out)
