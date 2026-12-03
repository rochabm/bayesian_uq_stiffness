"""LaTeX table helpers (booktabs) shared by the table scripts.

    num_tex(0.0123) -> "$0.01$",  num_tex(3.2e-6) -> "$3.20\\times10^{-6}$"
    sci_tex(3.2e-6, 1) -> "$3.2\\times10^{-6}$"
    pct_tex(0.0512) -> "$5.12$"
    booktabs("lcc", rows, header=..., caption=..., label=..., comment=...)
"""

DASH = "--"


def sci_tex(x, d=1):
    """Always a x 10^b in LaTeX math."""
    mant, exp = f"{x:.{d}e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def num_tex(x, d=2, dash=DASH):
    """Plain if 1e-2 <= |x| < 1e4 (one decimal less from 100 on), else a x 10^b; dash for None."""
    if x is None:
        return dash
    x = float(x)
    if x == 0.0:
        return "$0$"
    if 1e-2 <= abs(x) < 1e4:
        return f"${x:.{d}f}$" if abs(x) < 100 else f"${x:.{max(d-1,0)}f}$"
    return sci_tex(x, d)


def pct_tex(x, d=2, dash=DASH):
    """100 x in LaTeX math; dash for None."""
    return dash if x is None else f"${100.0*float(x):.{d}f}$"


def booktabs(colspec, rows, header=None, caption=None, label=None, comment=None,
             table_env=True):
    """A booktabs tabular, inside a table float unless table_env=False.

    rows: lists of cells (joined with ' & ' and ended with ' \\\\'), or ready lines
    (strings, e.g. a row already ending in '\\\\' or '\\midrule').
    header: the header line without the final ' \\\\' (followed by \\midrule).
    comment: first line of the file, written as '% comment'.
    Returns the text with a final newline.
    """
    L = []
    if table_env:
        L += [r"\begin{table}[htbp]", r"\centering"]
        if caption is not None:
            L.append(f"\\caption{{{caption}}}")
        if label is not None:
            L.append(f"\\label{{{label}}}")
    L += [f"\\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    if header is not None:
        L += [header + r" \\", r"\midrule"]
    L += [r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows]
    L += [r"\bottomrule", r"\end{tabular}"]
    if table_env:
        L.append(r"\end{table}")
    text = "\n".join(L) + "\n"
    return (f"% {comment}\n" + text) if comment else text
