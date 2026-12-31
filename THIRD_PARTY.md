# Work of others

Plugback itself is under the MIT licence (LICENSE). This file says what else is involved, where it comes from and under which terms.

## In this repository

| What | Where | Licence |
|---|---|---|
| **Rubi**, the rule-based integrator, by Albert D. Rich and others, https://rulebasedintegration.org | `plugback/integ/products.py`, `elliptic.py`, `waves.py` follow the families of its rules and its device of locally constant factors. No rule text and no test problem was taken over. | MIT, text in NOTICE |
| Licence texts of Pyodide, Python and the KaTeX fonts | `page/licences/` | the texts themselves |

No program text of any other project is meant to be here. If you find some, please report it like a wrong answer.

## Needed to run it (installed by pip, not part of this repository)

| Package | Tested versions | Licence |
|---|---|---|
| SymPy, https://www.sympy.org | 1.14.0 | BSD 3-clause. The plan for integrals by hand comes at run time from its module `manualintegrate`. |
| mpmath, https://mpmath.org | 1.3.0 | BSD 3-clause |
| python-flint, https://github.com/flintlib/python-flint | 0.9.0 | MIT. Its ready-made packages hold three separate libraries: FLINT 3.6.0, GMP 6.3.0 and MPFR 4.2.2, each under the GNU Lesser General Public License 3 or later (GMP also under the GPL 2 or later). |
| NumPy, https://numpy.org | 2.4.0, 2.6.0 | BSD 3-clause. Its ready-made packages for Linux also hold OpenBLAS (BSD) and runtime libraries of GCC (GPL 3 with the GCC runtime exception; LGPL 2.1 or later). |

## In the built web page (put together by `page/build.py`, not stored here)

The page hands out copies of Pyodide (MPL 2.0) with Python (PSF licence), SymPy, mpmath, python-flint with FLINT, GMP and MPFR (LGPL), NumPy, and KaTeX (MIT, fonts
OFL 1.1). Versions, sources and terms: `page/NOTICE`; the build puts all licence texts into the folder `licences/` of the page. The LGPL libraries
lie in the page as separate files of an unchanged package and can be exchanged.

## Optional

**FriCAS**, https://fricas.github.io, BSD 3-clause: a separate computer algebra program. When it is installed, Plugback can ask it for integrals as a program of its
own (`plugback/fricas.py`). Nothing of it is in this repository, and nothing needs it.

## Methods from books and papers

The mathematics comes from published work; the files that hold a method name its sources. Only the methods were used, written down anew. Named most often:
M. Bronstein, *Symbolic Integration I* (2005); E. L. Ince, *Ordinary Differential Equations*; E. Kamke, *Differentialgleichungen I*; the Digital Library of Mathematical
Functions (https://dlmf.nist.gov); papers of J. Kovacic, M. van Hoeij, E. Cheb-Terrab, D. J. Jeffrey, A. D. Rich, B. M. Trager.
