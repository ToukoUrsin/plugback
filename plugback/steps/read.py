"""Ordinary notation -> a problem in the language of SPEC section 1. No SymPy here: a page can show what was understood while the solver still loads.

    read(text) -> Reading: .problem (dict of SPEC section 2, also "integral" and "definite"), .tex (as it was typed), .notes (plain sentences)
                  or raises Refused(message): two readings are possible, or something is unknown. A refusal is always better than a guess.
    tex(node), text(node): the writers for the trees made here

Trees: ('n', Fraction) ('v', name) ('c', 'pi' 'E' 'I' 'oo') ('y', unknown) ('D', unknown, order, style) ('d', tree, order) derivative of an expression
('+', a, b, ..) ('-', a) ('*', a, b, ..) ('/', a, b) ('^', a, b) ('f', name, args) ('a', function, args) ('dl', name) a differential."""
import math
import re
from fractions import Fraction

FUNCS = {n: n for n in '''sin cos tan cot sec csc sinh cosh tanh coth sech csch exp log sqrt asin acos atan acot asec acsc asinh acosh atanh acoth asech acsch
floor ceiling erf erfc erfi gamma beta zeta digamma airyai airybi besselj bessely besseli besselk lambertw polylog Ei Si Ci li abs sign
legendrep legendreq hermite laguerre chebyshevt chebyshevu hyp2f1 hyp1f1 hyperu ellipk ellipe ellipf ellipeinc fresnels fresnelc Shi Chi'''.split()}
FUNCS.update({'ln': 'log', 'arcsin': 'asin', 'arccos': 'acos', 'arctan': 'atan', 'arccot': 'acot', 'arcsec': 'asec', 'arccsc': 'acsc', 'arcsinh': 'asinh', 'arccosh': 'acosh',
              'arctanh': 'atanh', 'arsinh': 'asinh', 'arcosh': 'acosh', 'artanh': 'atanh', 'arcoth': 'acoth', 'arcctg': 'acot', 'arctg': 'atan', 'tg': 'tan', 'ctg': 'cot',
              'min': 'min', 'max': 'max', 'heaviside': 'heaviside', 'step': 'heaviside', 'unitstep': 'heaviside', 'piecewise': 'piecewise',
              'cosec': 'csc', 'cotan': 'cot', 'sgn': 'sign', 'ceil': 'ceiling', 'signum': 'sign', 'lg': 'log10', 'cbrt': 'cbrt', 'log10': 'log10', 'log2': 'log2'})
CAPITAL = {n[0].upper() + n[1:]: v for n, v in FUNCS.items() if n not in ('gamma', 'beta', 'zeta', 'li', 'tg', 'lg')}
CAPITAL.update({'ArcSin': 'asin', 'ArcCos': 'acos', 'ArcTan': 'atan', 'ArcSinh': 'asinh', 'ArcCosh': 'acosh', 'ArcTanh': 'atanh', 'Gamma': 'gamma', 'UnitStep': 'heaviside', 'HeavisideTheta': 'heaviside'})
STEP = ('u', 'H', 'U', 'theta', 'Theta')                # names of the unit step, when what stands in the bracket fits
MAYBE = ('h', 's', 'S', 'sigma', 'eta', 'mu', 'epsilon', 'chi', 'nu', 'I')          # sometimes the unit step, sometimes a constant: asked
PLAIN = set('pqrvwzPQRVWYZ') | {'psi', 'rho', 'xi', 'tau'}                            # read as a factor, and said so
OTHER = '\ue009'                                              # "otherwise" inside piecewise(..)
PULSE = ('delta', 'Delta', 'dirac', 'Dirac', 'diracdelta', 'DiracDelta')
WITHOUT = set('sin cos tan cot sec csc sinh cosh tanh coth sech csch exp log log10 log2 sqrt cbrt asin acos atan acot asec acsc asinh acosh atanh'.split())   # may stand without brackets
GREEK = '''alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi rho sigma tau upsilon phi chi psi omega
Gamma Delta Theta Lambda Xi Sigma Upsilon Phi Psi Omega'''.split()
GREEK_CHARS = dict(zip('αβγδεζηθικλμνξρστυφχψωΓΔΘΛΞΣΥΦΨΩ', GREEK))
GREEK_CHARS.update({'ϕ': 'phi', 'ϵ': 'epsilon', 'ϑ': 'theta', 'ς': 'sigma', 'µ': 'mu'})
INSIDE = ['sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'sinh', 'cosh', 'tanh', 'exp', 'log', 'ln', 'sqrt', 'arcsin', 'arccos', 'arctan', 'pi', 'theta', 'omega', 'alpha', 'beta', 'lambda']
WORDS = set('if or of to the and for let is in on when with where given such that solve find a an by equation then as subject using'.split()) - {'a', 'as', 'by', 'an', 'is'}
UP, DOWN = '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿˣʸᵗᵃᵇᵏᵐⁱ', '0123456789+-()nxytabkmi'
LOW, LOWN = '₀₁₂₃₄₅₆₇₈₉₊₋ₙₓ', '0123456789+-nx'
SAFE = {'lambda': 'lam', 'I': 'I_', 'E': 'E_'}              # names the engine keeps for itself -> names it gets


class Refused(ValueError):
    """ask: (name, what stands in its bracket) when the unit step and a product are both possible; choices: [(what it means, the whole text spelled so)]"""
    def __init__(self, say, ask=None):
        ValueError.__init__(self, say)
        self.ask, self.choices = ask, []


IMPULSE = 'An impulse (Dirac delta) cannot be solved here yet; steps can, for example u(t - 2). For a product write a star: delta*(t - 2).'


class Reading:
    def __init__(self, problem, tex_, notes, names, trees):
        self.problem, self.tex, self.notes, self.names, self.trees = problem, [slim(t) for t in tex_], notes, names, trees
        self.doubt, self.choices = None, []                    # a reading that is likely but not sure: said beside the answer, with the other spelling


# ---------------------------------------------------------------- one line of plain characters
def _group(s, i):
    """s[i] is an opening brace: (inside, position behind the closing one)"""
    k = 0
    for j in range(i, len(s)):
        k += (s[j] == '{') - (s[j] == '}')
        if k == 0:
            return s[i + 1:j], j + 1
    raise Refused('A curly bracket { is not closed.')


def _arg(s, i):
    """argument of a LaTeX command: a group, a command or one character"""
    while i < len(s) and s[i] == ' ':
        i += 1
    if i >= len(s):
        raise Refused('The LaTeX text ends too early.')
    if s[i] == '{':
        return _group(s, i)
    m = re.compile(r'\\[A-Za-z]+').match(s, i)
    return (m.group(), m.end()) if m else (s[i], i + 1)


_LEIB_TOP = re.compile(r'\s*(?:\\?mathrm\s*)?d\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*(\\?[A-Za-z]+(?:_\{?\w+\}?)?)?\s*(?:\(\s*\w\s*\))?\s*$')
_LEIB_LOW = re.compile(r'\s*d\s*(\\?[A-Za-z]+)\s*(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*$')


def _upright(m):
    """\\mathrm{d} -> d, \\operatorname{sinh} -> sinh, \\mathit{om} -> one name, not o times m"""
    t = m.group(1).strip()
    if len(t) == 1:
        return ' ' + t if t.isdigit() else t
    return '\ue007' + t + '\ue008' if re.fullmatch('[A-Za-z]+', t) and t not in FUNCS and t not in CAPITAL and t not in WORDS and t not in GREEK and not re.fullmatch('d[a-z]', t) and '\\text{' not in m.group() else ' ' + t + ' '


def _cases(m):
    """rows with a value and a condition -> piecewise(..); other rows are a system"""
    rows = [q for q in re.split(r'\\\\(?:\[[^\]]*\])?', m.group(1)) if q.strip()]
    if len(rows) < 2 or not any(re.search(r'<|>|\\[lg]e|≤|≥', q) for q in rows) or not all(re.search(r'<|>|\\[lg]e|≤|≥|otherwise|else', q) for q in rows):
        return m.group()
    o = []
    for q in rows:
        a, _, b = q.partition('&') if '&' in q else re.match(r'(.*?)(,|(?<![A-Za-z])(?:if|for|when)(?![A-Za-z]))(.*)$', q + ' ,', re.S).groups()
        b = re.sub(r'^\s*(?:,|if|for|when)(?![A-Za-z])|[,.;\s]+$', '', re.sub(r'\\(?:quad|qquad|[,;: ])', ' ', b).strip()).strip()
        o += [re.sub(r'[,\s]+$', '', a), '' if re.search('otherwise|else', b) else b]
    return ' piecewise(' + ', '.join(q or OTHER for q in o) + ') '


def _latex(s):
    s = re.sub(r'\\(?:mathrm|text|operatorname|mathbf|mathit|mathcal|mathscr|mathbb|mathsf|mathfrak|boldsymbol|rm|mathop)\s*\*?\s*\{([^{}]*)\}', _upright, s)
    s = re.sub(r'\\(?:left|right|displaystyle|textstyle|limits|nolimits|bigl|bigr|Bigl|Bigr|big|Big|biggl|biggr|rm)(?![A-Za-z])\s*\.?', '', s)
    s = re.sub(r'\\begin\s*\{cases\}(.*?)\\end\s*\{cases\}', _cases, s, flags=re.S)
    s = re.sub(r'\\(?:begin|end)\s*\{(?:cases|aligned|align\*?|array|equation\*?|gathered)\}(?:\{[lcr]+\})?', ' ', s)
    s = re.sub(r'\$(?!\d)|(?<![A-Za-z])\$', ' ', s.replace('\\\\', ' ; ').replace('&', ' '))
    s = re.sub(r'\\[()\[\]]', ' ', s)
    s = s.replace('\\!', '')
    s = re.sub(r'\\[,;: ]|~|\\q?quad(?![A-Za-z])', ' ', s)
    s = s.replace('\\{', ' ').replace('\\|', '|')
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == '\\':
            m = re.compile(r'\\([A-Za-z]+)').match(s, i)
            if not m:
                raise Refused('I do not know the LaTeX sign %s.' % s[i:i + 2])
            w, i = m.group(1), m.end()
            if w in ('frac', 'dfrac', 'tfrac', 'cfrac'):
                a, i = _arg(s, i)
                b, i = _arg(s, i)
                p, q = _LEIB_TOP.match(a), _LEIB_LOW.match(b)
                if p and q:
                    if (p.group(1) or '1') != (q.group(2) or '1'):
                        raise Refused('The orders above and below do not agree in the derivative %s over %s.' % (a, b))
                    n = int(p.group(1) or 1)
                    out.append(' \ue000%s:%s:%d\ue001 ' % (_latex(p.group(2)).strip(), _latex(q.group(1)).strip(), n) if p.group(2) else ' \ue002%s:%d\ue003 ' % (_latex(q.group(1)).strip(), n))
                else:
                    out.append('((%s)/(%s))' % (_latex(a), _latex(b)))
            elif w == 'sqrt':
                n = None
                m = re.compile(r'\s*\[([^\]]*)\]').match(s, i)
                if m:
                    n, i = m.group(1), m.end()
                a, i = _arg(s, i)
                out.append(' sqrt(%s)' % _latex(a) if n in (None, '2') else '((%s)^(1/(%s)))' % (_latex(a), _latex(n)))
            elif w in ('dot', 'ddot', 'dddot'):
                a, i = _arg(s, i)
                out.append(' ' + _latex(a).strip() + '\ue004' * len(w[:-2]) + ' ')
            elif w in ('cdot', 'times', 'ast', 'cdotp'):
                out.append('*')
            elif w == 'div':
                out.append('/')
            elif w == 'prime':
                out.append("'")
            elif w == 'infty':
                out.append(' oo ')
            elif w == 'int':
                out.append(' int ')
            elif w in ('lvert', 'rvert', 'vert', 'mid'):
                out.append('|')
            elif w in ('to', 'le', 'ge', 'leq', 'geq'):
                out.append({'le': '<', 'leq': '<', 'ge': '>', 'geq': '>'}.get(w, ' to '))
            elif w in GREEK or w in FUNCS or w == 'pi' or w == 'e' or w in ('varphi', 'vartheta', 'varepsilon', 'varTheta'):
                w = w[3:] if w.startswith('var') else w
                out.append(' ' + w + ('' if w in GREEK and re.match(r'\s*[(\[]', s[i:]) else ' '))
                i += len(re.match(r'\s*', s[i:]).group()) if w in GREEK and re.match(r'\s*[(\[]', s[i:]) else 0
            elif w == 'partial':
                raise Refused('This has partial derivatives. Only ordinary differential equations (one variable) can be solved here.')
            else:
                raise Refused('I do not know the LaTeX command \\%s.' % w)
        elif c in '^_':
            j = i + 1
            while j < len(s) and s[j] == ' ':
                j += 1
            if j < len(s) and (s[j] == '{' or s[j] == '\\'):
                a, i = _arg(s, j)
                a = _latex(a).strip()
                m = re.fullmatch(r'\(\s*(\d+)\s*\)', a)
                if c == '_':
                    out.append('_' + a if re.fullmatch(r'\w+', a) else '_(' + a + ')')
                elif m:
                    out.append('\ue005%s\ue006' % m.group(1))
                elif a and not a.replace("'", '').replace(' ', ''):
                    out.append(a.replace(' ', ''))
                elif a.isdigit():
                    out.append('^' + a)                         # y^{4} is a power, y^{(4)} a derivative
                else:
                    out.append('^(' + a + ')')
            else:
                out.append(c)
                i += 1
        elif c == '{':
            a, i = _group(s, i)
            out.append('{' + _latex(a) + '}')
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def plain(s):
    """any typed or pasted text -> one line of plain characters; derivatives of the d/dx kind become marks"""
    if len(s) > 4000:
        raise Refused('This is too long (more than 4,000 characters).')
    s = re.sub(r'<sup>(.*?)</sup>', r'^(\1)', s)
    s = re.sub(r'<sub>(.*?)</sub>', r'_\1', s)
    s = s.replace('\u200b', '').replace('\ufeff', '').replace('\u2061', '').replace('\u2062', '*')
    s = re.sub('[\u00a0\u2000-\u200a\u202f\u205f\t]', ' ', s)
    s = re.sub('⁽([⁰¹²³⁴⁵⁶⁷⁸⁹]+)⁾', lambda m: '\ue005%s\ue006' % ''.join(DOWN[UP.index(c)] for c in m.group(1)), s)
    up = lambda m: ''.join(DOWN[UP.index(c)] for c in m.group())
    s = re.sub('[%s]+' % UP, lambda m: '^' + up(m) if up(m).isdigit() else '^(' + up(m) + ')', s)         # y³ is a power, never a derivative
    s = re.sub('[%s]+' % LOW, lambda m: '_' + ''.join(LOWN[LOW.index(c)] for c in m.group()), s)
    import unicodedata
    s = ''.join(unicodedata.normalize('NFD', c) if c in 'ẋẏżẍÿẅ' + 'ḟġḣṙṡṫṗ' else c for c in s)
    s = s.replace('\u0308', '\ue004\ue004').replace('\u0307', '\ue004')
    for a, b in (('′', "'"), ('″', "''"), ('‴', "'''"), ('⁗', "''''"), ('’', "'"), ('‘', "'"), ('´', "'"), ('`', "'"), ('”', "''"), ('“', "''"), ('"', "''"), ('×', '*'), ('·', '*'), ('⋅', '*'), ('∙', '*'),
                 ('•', '*'), ('∗', '*'), ('÷', '/'), ('∕', '/'), ('⁄', '/'), ('−', '-'), ('–', '-'), ('—', '-'), ('‐', '-'), ('√', ' sqrt '), ('⌊', ' floor('), ('⌋', ')'), ('⌈', ' ceiling('), ('⌉', ')'), ('∛', ' cbrt '), ('∞', ' oo '), ('∫', ' int '),
                 ('π', ' pi '), ('ℯ', ' e '), ('𝑒', ' e '), ('ⅇ', ' e '), ('ⅆ', 'd'), ('≤', '<'), ('≥', '>'), ('＝', '='), ('½', '(1/2)'), ('¼', '(1/4)'), ('¾', '(3/4)'), ('∣', '|')):
        s = s.replace(a, b)
    s = ''.join(unicodedata.normalize('NFKC', c) if '\U0001d400' <= c <= '\U0001d7ff' or c in 'ℋℎ𝟙' else c for c in s)       # script and bold letters
    if '∂' in s:
        raise Refused('This has partial derivatives. Only ordinary differential equations (one variable) can be solved here.')
    for c, n in GREEK_CHARS.items():
        s = s.replace(c, '\ue007' + n + '\ue008')
    s = _latex(s.replace('**', '^').replace('==', '=')).replace('<=', '<').replace('>=', '>').replace('=<', '<')
    s = SHIFTED.sub(shifted, inner_words(s))
    s = s.replace('\ue008', '\ue008').replace('\n', ' ; ').replace('\r', ' ')
    n = r'(\ue007[A-Za-z]+\ue008(?:_?\d+)?|theta|omega|phi|psi|rho|[A-Za-z](?:_\w+|\d+)?)'
    app = r'(?:\s*[(\[]\s*[a-zA-Z]+\s*[)\]])?'
    p1, p2 = r'd\s*\^?\s*\(?\s*(\d)\s*\)?\s*' + n + app, r'd\s*(\ue007[A-Za-z]+\ue008|[A-Za-z])\s*\^?\s*\(?\s*(\d)\s*\)?'

    def second(m):
        if m.group(1) != m.group(4):
            raise Refused('The orders above and below do not agree in the derivative %s.' % m.group().strip())
        return ' \ue000%s:%s:%s\ue001 ' % (m.group(2), m.group(3), m.group(1))
    s = re.sub(r'\(\s*' + p1 + r'\s*\)\s*/\s*\(\s*' + p2 + r'\s*\)', second, s)
    s = re.sub(p1 + r'\s*/\s*' + p2, second, s)
    one = lambda m: ' \ue000%s:%s:1\ue001 ' % m.groups()
    v = r'(\ue007[A-Za-z]+\ue008|theta|[A-Za-z])'
    s = re.sub(r'\(\s*d\s*' + n + app + r'\s*\)\s*/\s*\(\s*d\s*' + v + r'\s*\)', one, s)
    s = re.sub(r'd\s?' + n + app + r'\s*/\s*d\s?' + v + r'(?![A-Za-z0-9_^\'])', one, s)
    s = re.sub(r'd\s*\^\s*\(?\s*(\d)\s*\)?\s*/\s*d\s*' + v + r'\s*\^\s*\(?\s*(\d)\s*\)?', lambda m: ' \ue002%s:%s\ue003 ' % (m.group(2), m.group(1)) if m.group(1) == m.group(3) else m.group(), s)
    s = re.sub(r'(?<![A-Za-z])d\s*/\s*d\s*' + v + r'(?![A-Za-z0-9_^\'])', lambda m: ' \ue002%s:1\ue003 ' % m.group(1), s)
    return re.sub(' +', ' ', s).strip()


SHIFTED = re.compile(r'(?<![A-Za-z_\ue007])(\ue007(?:theta|Theta)\ue008|theta|Theta|u|U|H)\s*_\s*(\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)|\{[^{}]*\}|(?:\d+(?:\.\d+)?|[a-z](?![a-z]))?\s*\*?\s*(?:pi(?![A-Za-z]))?\s*(?:/\s*\d+)?)\s*\(\s*([a-z])\s*\)')


def shifted(m):
    """u_{2 pi}(t), u_{pi/2}(t), u_1.5(t): the step at that place; u_2(t) and u_c(t) are read later"""
    a = m.group(2).strip()
    a = a[1:-1].strip() if a[:1] in '({' else a
    if not a or re.fullmatch(r'\d+|[a-z]' if re.search(r"_\s*\{?%s\}?\s*'" % re.escape(a), m.string) else r'\d+', a):
        return '%s_%s(%s)' % (m.group(1), a, m.group(3)) if a else m.group()
    return ' %s(%s - (%s))' % (m.group(1), m.group(3), a)


def inner_words(s):
    """inside piecewise(..): "and" -> &, "True" and "otherwise" -> the sign for the rest"""
    o, i = [], 0
    for m in re.finditer(r'piecewise\s*([(\[])', s, re.I):
        if m.start() < i:
            continue
        k = 0
        for j in range(m.start(1), len(s)):
            k += (s[j] in '([{') - (s[j] in ')]}')
            if k == 0:
                break
        t = re.sub(r'(?<![A-Za-z])and(?![A-Za-z])', '&', s[m.start(1):j + 1])
        o += [s[i:m.start(1)], re.sub(r'(?<![A-Za-z])(?:true|otherwise|else)(?![A-Za-z])|' + OTHER, ' & ', t, flags=re.I)]
        i = j + 1
    return ''.join(o) + s[i:]


def rules(s):
    """"= 0 for t < 2, 3 for t > 2", "= {0, t < 2; 3, otherwise}" -> "= piecewise(0, t < 2, 3, ..)"; at least two pieces, else nothing is changed"""
    words = re.compile(r'(for|if|when|where|and|otherwise|elsewhere|else)(?![A-Za-z])')
    i = k = 0
    while i < len(s):
        k += (s[i] in '([{') - (s[i] in ')]}')
        i += 1
        if s[i - 1] != '=' or k:
            continue
        j = i
        while j < len(s) and s[j] == ' ':
            j += 1
        end, stop = j, len(s)
        if s[j:j + 1] == '{':
            try:
                stop = _group(s, j)[1] - 1
            except Refused:
                return s
            j += 1
        parts, sep, a, d, n = [], '', j, 0, j                    # (separators before it, text, place behind it)
        while n <= stop:
            m = words.match(s, n) if n < stop and d == 0 and not s[n - 1].isalpha() else None
            if n == stop or d == 0 and s[n] in ',;' or m:
                q = s[a:n].strip()
                if q:
                    parts.append((sep, q, n))
                    sep = ''
                sep += ' ' + (m.group() if m else s[n:n + 1])
                n = a = m.end() if m else n + 1
                continue
            d += (s[n] in '([{') - (s[n] in ')]}')
            n += 1
        parts.append((sep, '', stop))
        rows, rest, z, cond = [], None, 0, lambda q: re.search('[<>]', q)
        name = re.search(r'((?<![A-Za-z])[A-Za-z]\w*\s*(?:\(\s*\w\s*\))?)\s*$', s[:i - 1])        # f(t) = 0 if t < 3, f(t) = 1 if t > 3
        if name:
            parts = [(a, re.sub('^' + re.escape(name.group(1)) + r'\s*=\s*', '', b), n) for a, b, n in parts]
        while z < len(parts):
            sp_, q, n = parts[z]
            if '=' in q or cond(q) or not q:
                break
            if rows and re.search('otherwise|else', sp_):
                rest, end = q, n
                break
            if z + 1 == len(parts):
                break
            if re.search('otherwise|else', parts[z + 1][0]) and rows:
                rest = q
                end = s.find('otherwise', n) + 9 if 'otherwise' in parts[z + 1][0] else s.find('else', n) + (9 if 'elsewhere' in parts[z + 1][0] else 4)
                break
            c = parts[z + 1]
            if not cond(c[1]) or '=' in c[1]:
                break
            t, z, end = c[1], z + 2, c[2]
            while z < len(parts) and parts[z][0].split()[-1:] == ['and'] and cond(parts[z][1]):
                t, end, z = t + ' & ' + parts[z][1], parts[z][2], z + 1
            rows.append((q, t))
        if len(rows) + (rest is not None) > 1:
            if stop < len(s):
                end = stop + 1
            new = ' piecewise(' + ', '.join('%s, %s' % r for r in rows) + (', ' + rest if rest is not None else '') + ')'
            return rules_from(s, i, new, end)
    return s


def rules_from(s, i, new, end):
    return s[:i] + new + rules(s[end:]) if '=' in s[end:] else s[:i] + new + s[end:]


# ---------------------------------------------------------------- tokens: (kind, value, glued to the one before, place)
TOK = re.compile(r"""(?P<space>\s+)|(?P<num>\d+\.\d+|\d+|\.\d+)|\ue000(?P<leib>[^\ue001]*)\ue001|\ue002(?P<oper>[^\ue003]*)\ue003|\ue005(?P<ord>\d+)\ue006
|\ue007(?P<greek>[A-Za-z]+)\ue008|(?P<word>[A-Za-z]+)|(?P<prime>'+)|(?P<dot>\ue004+)|(?P<op>\.\.|[-+*/^()=\[\]{},|<>_.$&])""", re.X)


def tokens(s):
    out, i, glued = [], 0, False
    while i < len(s):
        m = TOK.match(s, i)
        if not m:
            raise Refused('I cannot read the sign "%s".' % s[i])
        k = m.lastgroup
        if k == 'space':
            glued = False
        else:
            out.append((k, m.group(k), glued, i))
            glued = True
        i = m.end()
    return out


def split_word(w, known=()):
    """a run of letters -> pieces: functions, Greek names, single letters; None when it looks like a word"""
    if w in known or w in FUNCS or w in CAPITAL or w in GREEK or w in ('pi', 'Pi', 'oo', 'diff', 'Derivative', 'Diff', 'Eq', 'infinity', 'Infinity', 'inf', 'infty', 'int') or len(w) == 1:
        return [w]
    if w in WORDS:
        return None
    for i in range(len(w)):
        for f in sorted(INSIDE, key=len, reverse=True):
            if w.startswith(f, i):
                a = split_word(w[:i], known) if i else []
                b = split_word(w[i + len(f):], known) if i + len(f) < len(w) else []
                return None if a is None or b is None else a + [f] + b
    if len(w) > 3 and not (len(w) == 4 and w[-2] == 'd'):
        return None
    return list(w)


def pieces(toks, known=()):
    """words cut into names; a name takes its index: y_1, k1; dx becomes a differential"""
    out, i = [], 0
    while i < len(toks):
        k, v, g, at = toks[i]
        if k == 'greek':
            out.append(('name', v, g, at))
        elif k != 'word':
            if k == 'num' and g and v in ('10', '2') and out and out[-1][1] == 'log' and i + 1 < len(toks) and toks[i + 1][1] in ('(', '[') and toks[i + 1][2]:
                out[-1] = ('name', 'log' + v, out[-1][2], out[-1][3])
            elif k == 'op' and v == '_' or k == 'num' and g and out and out[-1][0] == 'name' and toks[i - 1][0] in ('word', 'greek') and out[-1][1] not in FUNCS and out[-1][1] not in CAPITAL and '.' not in v:
                sub = v if k == 'num' else None
                if sub is None:
                    i += 1
                    if i >= len(toks) or toks[i][0] not in ('num', 'word') or not out or out[-1][0] != 'name' or '.' in toks[i][1]:
                        if not out or out[-1][0] == 'name' and out[-1][1] in ('log', 'ln'):
                            out.append(('op', '_', True, at))
                            continue
                        raise Refused('I cannot read what stands after the underscore.')
                    sub = toks[i][1]
                    if out[-1][1] in ('log', 'ln'):
                        out.append(('op', '_', True, at))
                        continue
                    if toks[i][0] == 'num' and i + 1 < len(toks) and toks[i + 1][0] == 'word' and toks[i + 1][2]:
                        pass
                n = out[-1]
                if n[1] == 'd':
                    raise Refused('I cannot read "d%s".' % sub)
                out[-1] = ('name', n[1] + ('_' if k == 'op' else '#') + sub, n[2], n[3])
            else:
                out.append((k, v, g, at))
        else:
            p = split_word(v, known)
            if p is None:
                raise Refused('I do not know the word "%s".%s' % (v, ' For a product put a star between the letters.' if len(v) < 6 else ''))
            nxt = toks[i + 1] if i + 1 < len(toks) else (None, None, False, 0)
            if len(p) > 1 and 'e' in p and not (p.index('e') == len(p) - 1 and nxt[1] == '^' and nxt[2]):
                raise Refused('I do not know the name "%s". Is e in it Euler\'s number? Then put a star before and after it.' % v)
            j = 0
            while j < len(p):
                if p[j] == 'd' and j + 1 < len(p) and len(p[j + 1]) == 1 and j + 2 == len(p) or p[j] == 'd' and j + 1 < len(p) and p[j + 1] in GREEK:
                    out.append(('dl', p[j + 1], g and j == 0 or j > 0, at + j))
                    j += 2
                    continue
                out.append(('name', p[j], g if j == 0 else True, at + j))
                j += 1
        i += 1
    # d theta, d x with a space
    o = []
    for t in out:
        if o and o[-1][0] == 'name' and o[-1][1] == 'd' and t[0] == 'name' and (not t[2] or t[1] in GREEK) and re.fullmatch('[a-z]|theta|phi', t[1]) and t[1] not in ('a', 'b', 'c', 'k'):
            o[-1] = ('dl', t[1], o[-1][2], o[-1][3])
        else:
            o.append(t)
    return o


# ---------------------------------------------------------------- the reader of one expression
class Expr:
    def __init__(self, toks, ctx):
        self.t, self.i, self.c, self.bars, self.bare = toks, 0, ctx, 0, None

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else (None, None, False, -1)

    def isop(self, *v, k=0):
        t = self.peek(k)
        return t[0] == 'op' and t[1] in v

    def take(self):
        t = self.peek()
        self.i += 1
        return t

    def need(self, v):
        if not self.isop(v):
            if v in ')]':
                raise Refused('A bracket is not closed.' if self.peek()[0] is None else 'I expected a closing bracket before "%s".' % show(self.peek()))
            raise Refused('I expected "%s" here: "%s".' % (v, show(self.peek())))
        self.i += 1

    def all(self):
        e = self.sum()
        if self.peek()[0] is not None:
            t = self.peek()
            if t[1] in (')', ']'):
                raise Refused('There is a closing bracket too many.')
            raise Refused('I cannot read this from "%s" on.' % show(t))
        return e

    def sum(self):
        if self.peek()[0] is None or self.isop('=', ')', ']', ','):
            raise Refused('Something is missing%s.' % (' before "%s"' % show(self.peek()) if self.peek()[0] else ' at the end'))
        o = [self.term()]
        while self.isop('+', '-'):
            s = self.take()[1]
            if self.peek()[0] is None:
                raise Refused('Something is missing after "%s".' % s)
            b = self.term()
            o.append(b if s == '+' else ('-', b))
        return o[0] if len(o) == 1 else ('+', *o)

    def term(self):
        sign = 0
        while self.isop('+', '-'):
            sign += self.take()[1] == '-'
        a = self.product(first=True)
        while self.isop('*', '/'):
            op = self.take()
            if op[1] == '*':
                self.guard_star(op)
                b = self.product()
                a = mul(a, b)
            else:
                self.guard_slash(op)
                before = a
                b = self.product(den=True)
                if isinstance(b, tuple) and b[0] == 'split':        # 1/2 x
                    a = mul(('/', before, b[1]), b[2])
                else:
                    a = ('/', before, b)
        self.bare = None
        return ('-', a) if sign % 2 else a

    # -- a function without brackets makes the signs after it doubtful
    def guard_star(self, op):
        b = self.bare
        if not b:
            return
        n = self.peek()
        if b[1] and n[0] in ('name', 'num') or op[2] and n[0] in ('name', 'num') and not is_func(n) and not (n[0] == 'name' and n[1] == 'e'):
            raise Refused('It is not clear how far %s reaches. Please put its argument in brackets.' % b[0])

    def guard_slash(self, op):
        b = self.bare
        if not b:
            return
        n = self.peek()
        if op[2] and (n[0] == 'num' or n[0] == 'name' and not is_func(n) and n[1] != self.c.var) or b[1]:
            raise Refused('It is not clear whether the fraction belongs to %s. Please put its argument in brackets.' % b[0], ask=('/', b[0]))

    def product(self, first=False, den=False):
        """factors side by side"""
        self.bare = None
        s = False
        while self.isop('+', '-') and not first:
            s ^= self.take()[1] == '-'
        o, places = [self.power()], [self.i]
        while True:
            t = self.peek()
            if t[0] is None or t[0] == 'op' and t[1] not in ('(', '[', '|') or t[0] == 'op' and t[1] == '|' and self.bars:
                break
            if t[0] == 'dl' and den and o[0][0] != 'dl':
                break
            if t[0] in ('prime', 'dot', 'ord'):
                raise Refused('A prime stands in a place where I cannot read it.')
            if t[0] == 'num' and not (t[1] == '1' and self.isop('(', '[', k=1) and self.peek(1)[2] and self.c.var in [q[1] for q in self.t[self.i + 2:self.close(self.i + 1)]]):
                raise Refused('A number stands directly after something else ("%s"). For a power write ^, for a product write *.' % show(t))
            if den:
                if self.t[self.i - 1][0] == 'num' and not t[2] and len(o) == 1:         # 1/2 x
                    r = self.product()
                    return ('split', o[0], r)
                raise Refused('It is not clear what belongs under the fraction line before "%s". Please use brackets: 1/(2x) or (1/2)x.' % show(t))
            b = self.bare
            if b and (t[0] == 'op' or t[0] == 'name' and not is_func(t) and t[1] not in ('e',)) and self.peek(1)[0] != 'prime':
                raise Refused('It is not clear how far %s reaches. Please put its argument in brackets.' % b[0])
            self.bare = None
            o.append(self.power())
        r = o[0] if len(o) == 1 else ('*', *o)
        return ('-', r) if s else r

    def power(self):
        at = self.i
        b = self.atom()
        t = self.peek()
        if self.isop('^'):
            e = self.exponent(b, at)
            r = ('^', b, e)
            if self.isop('^'):
                self.take()
                r = ('^', b, ('^', e, self.simple()))
            if b[0] in ('y', 'D') and self.isop('(') and self.peek()[2]:
                if self.close(self.i) == self.i + 2 and self.peek(1)[1] == self.c.var:
                    raise Refused('Please write the power behind the bracket: y(x)^2.')
            return r
        if t[0] in ('prime', 'dot') and b[0] in ('+', '*', '/', '-', '^', 'f') and self.t[self.i - 1][1] in (')', ']') and t[2]:
            self.take()
            return self.after(('d', b, len(t[1])))
        return b

    def after(self, b):
        if self.isop('^'):
            return ('^', b, self.exponent(b, self.i))
        return b

    def exponent(self, b, at):
        """what stands after ^ ; refuses e^2x, x^1/2, e^ax"""
        self.take()
        neg = False
        while self.isop('-', '+'):
            neg ^= self.take()[1] == '-'
        t = self.peek()
        e = self.simple()
        n = self.peek()
        base = b[0] == 'n' or b == ('c', 'E')
        if t[0] == 'num':
            if n[0] == 'name' and base and not is_func(n) or n[0] == 'op' and n[1] in ('(', '[') and base:
                raise Refused('It is not clear how much belongs to the exponent. Please use brackets: e^(2x) or e^2*x.')
            if n[2] and n[0] == 'name' and b == ('v', n[1]):
                raise Refused('%s^%s%s is not clear. Please use brackets or a star.' % (n[1], show(t), n[1]))
            if self.isop('/') and e == ('n', Fraction(1)) and not neg:
                raise Refused('x^1/2 can be read in two ways. Please write x^(1/2) or sqrt(x).')
            if self.isop('/') and base and n[2]:
                if e == ('n', Fraction(1)):
                    raise Refused('It is not clear how much belongs to the exponent. Please use brackets, for example e^(x/2).')
                self.over(b, e, neg)
        elif t[0] == 'name':
            if n[2] and n[0] == 'name' and not is_func(n):
                raise Refused('It is not clear how much belongs to the exponent. Please use brackets: e^(a*x).')
            if base and self.isop('/') and n[2]:
                self.over(b, e, neg)
            elif base and (self.isop('*') and n[2] and n[2] and self.peek(1)[0] in ('name', 'num') and not is_func(self.peek(1))):
                raise Refused('It is not clear how much belongs to the exponent. Please use brackets, for example e^(2*x).')
        return ('-', e) if neg else e

    def over(self, b, e, neg):
        """e^x/2 is (e^x)/2, as in every program; said beside the formula"""
        n = self.peek(1)
        p = '%s^%s' % (say(b), ('-' if neg else '') + say(e))
        if n[0] in ('num', 'name'):
            self.c.said.append('%s/%s is read as (%s)/%s. For the other reading write %s^(%s/%s).' % (p, show(n), p, show(n), say(b), p.split('^', 1)[1], show(n)))

    def simple(self):
        t = self.peek()
        if t[0] == 'num':
            return self.number()
        if self.isop('(', '['):
            return self.bracket()
        if t[0] == 'name' and not is_func(t) or t[0] == 'leib':
            return self.atom(power=True)
        if t[0] == 'name' and is_func(t) and self.isop('(', '[', k=1):
            return self.atom()
        if t[0] == 'op' and t[1] == '|' and not self.bars:
            return self.atom()
        raise Refused('Please put the exponent in brackets.')

    def number(self):
        v = self.take()[1]
        n = self.peek()
        if n[0] == 'name' and n[1] == 'e' and n[2] and (self.peek(1)[0] == 'num' or self.isop('-', '+', k=1) and self.peek(2)[0] == 'num' and self.peek(1)[2] and self.peek(2)[2]):
            raise Refused('Please write numbers without e: 0.002 or 2*10^(-3).')
        if self.isop('.') and n[2]:
            raise Refused('I cannot read the number near "%s.".' % v)
        return ('n', Fraction(v))

    def bracket(self):
        self.take()
        old, self.bars = self.bars, 0
        e = self.sum()
        self.bars = old
        if self.isop(','):
            raise Refused('A comma stands inside a bracket. Write decimals with a point.')
        self.bare = None
        if self.isop(')', ']'):
            self.take()
            return e
        self.need(')')

    def close(self, i):
        """place of the bracket that closes the one at i"""
        k = 0
        for j in range(i, len(self.t)):
            if self.t[j][0] == 'op':
                k += (self.t[j][1] in '([{') - (self.t[j][1] in ')]}')
                if k == 0:
                    return j
        raise Refused('A bracket is not closed.')

    def args(self):
        self.take()
        o = []
        old, self.bars = self.bars, 0
        while True:
            o.append(self.sum())
            if self.isop(','):
                self.take()
                continue
            if self.isop(')', ']'):
                self.take()
                self.bars = old
                return o
            self.need(')')

    def atom(self, power=False):
        c = self.c
        k, v, g, at = self.peek()
        if k == 'num':
            if v == '1' and self.isop('(', '[', k=1) and self.peek(1)[2]:
                self.i += 1
                r = self.switch('1', g)
                if r:
                    return r
                self.i -= 1
            return self.number()
        if k == 'op' and v in ('(', '['):
            return self.bracket()
        if k == 'op' and v == '|':
            self.take()
            old, self.bars = self.bars, 1
            e = self.sum()
            if not self.isop('|'):
                raise Refused('A bar | is not closed.')
            self.take()
            self.bars = old
            return ('f', 'abs', [e])
        if k == 'leib':
            self.take()
            u, x, n = v.split(':')
            u, x = clean(u), clean(x)
            if u not in c.unknown:
                raise Refused('I cannot read the derivative of %s.' % u)
            return self.applied(('D', u, int(n), 'd'))
        if k == 'oper':
            self.take()
            x, n = v.split(':')
            if self.isop('(', '['):
                e = self.bracket()
            elif self.peek()[0] in ('name', 'leib') and not is_func(self.peek()):
                e = self.atom()
            else:
                raise Refused('Please put what d/d%s works on in brackets.' % clean(x))
            return self.unknown_d(e, int(n))
        if k == 'dl':
            self.take()
            return ('dl', v)
        if k == 'name':
            if v in ('diff', 'Diff', 'Derivative') or v == 'D' and self.isop('[', k=1):
                return self.diff_call()
            if is_func(self.peek()):
                return self.function()
            return self.name(power)
        if k is None:
            raise Refused('Something is missing at the end.')
        if k == 'op' and v in ('*', '/', '^'):
            raise Refused('Something is missing before "%s".' % v)
        raise Refused('I cannot read "%s" here.' % show((k, v)))

    def unknown_d(self, e, n):
        if n == 0:
            return e
        return ('D', e[1], n, 'd') if e[0] == 'y' else ('D', e[1], e[2] + n, 'd') if e[0] == 'D' else ('d', e, n)

    def diff_call(self):
        """diff(y(x), x, 2), diff(y(x), x$2), Derivative(y(x), (x, 2)), D[y[x], {x, 2}]"""
        self.take()
        if not self.isop('(', '['):
            raise Refused('Please write diff(y(x), x).')
        self.take()
        e, n = self.sum(), 0
        while self.isop(','):
            self.take()
            br = self.isop('(', '{')
            if br:
                self.take()
            t = self.take()
            if t[0] == 'num' and n and t[1].isdigit():
                n += int(t[1]) - 1
                continue
            if t[0] != 'name' or t[1] != self.c.var:
                raise Refused('I cannot read the derivative with respect to "%s".' % show(t))
            n += 1
            if self.isop('$') or br and self.isop(','):
                self.take()
                q = self.take()
                if q[0] != 'num' or not q[1].isdigit():
                    raise Refused('I cannot read the order of a derivative.')
                n += int(q[1]) - 1
            if br:
                if not self.isop(')', '}'):
                    raise Refused('A bracket is not closed.')
                self.take()
        if not self.isop(')', ']'):
            self.need(')')
        self.take()
        if not n:
            raise Refused('Please say with respect to what the derivative is: diff(y(x), x).')
        return self.after(self.unknown_d(e, n))

    def name(self, power):
        c = self.c
        _, v, g, at = self.take()
        if v in c.unknown or v.replace('#', '') in c.unknown:
            v = v.replace('#', '')
            n = self.peek()
            if n[0] in ('prime', 'dot'):
                if not n[2]:
                    raise Refused('A prime stands alone.')
                self.take()
                b = ('D', v, len(n[1]), 'dot' if n[0] == 'dot' else "'")
            elif n[0] == 'ord':
                self.take()
                b = ('D', v, int(n[1]), "'")
            elif self.isop('^') and self.isop('(', k=1) and self.peek(2)[0] == 'num' and self.isop(')', k=3) and self.peek(2)[1].isdigit():
                m = int(self.peek(2)[1])
                others = c.orders
                if m >= 3 and (not others or max(others) >= (2 if m > 3 else 4)):
                    self.i += 4
                    b = ('D', v, m, "'")
                elif m == 1 or m >= 3 or not others:
                    raise Refused("%s^(%d) can be a power or a derivative. Please write %s^%d or diff(%s, %s, %d)." % (v, m, v, m, v, c.var, m))
                else:
                    b = ('y', v)
            else:
                b = ('y', v)
            b = self.applied(b)
            n = self.peek()
            if n[0] in ('prime', 'dot') and n[2] and b[0] == 'y':                     # y(x)'
                self.take()
                b = ('D', v, len(n[1]), "'")
            while self.isop('.') and self.peek(1)[1] == 'diff' and self.isop('(', k=2):       # y(x).diff(x, 2)
                self.i += 3
                b = self.unknown_d(b, self.orders_list())
            return b
        if '#' in v:
            root = v.split('#')[0]
            if (root == c.var or root in c.unknown) and v.split('#')[1] != '0' and not c.value or root in ('e', 'd'):
                raise Refused('"%s" is not clear. For a power write %s^%s.' % (v.replace('#', ''), root, v.split('#')[1]))
            v = v.replace('#', '')
        if v == 'D' and self.isop('^') or v == 'D' and c.unknown:
            if self.isop('^', '(') or self.peek()[0] == 'name' and self.peek()[1] in c.unknown:
                raise Refused("I do not read D as d/d%s. Please write y', y'' and so on." % c.var)
        if v in ('oo', 'infinity', 'Infinity', 'inf', 'infty'):
            return ('c', 'oo')
        if v in ('pi', 'Pi'):
            return ('c', 'pi')
        if v == 'e':
            c.used.add('e')
            return ('c', 'E')
        if v == 'E' and v != c.var:
            if self.isop('^'):
                c.used.add('e')
                return ('c', 'E')
            raise Refused("Is E Euler's number? Then write e. For a constant please take another letter.")
        if v == 'I' and v != c.var:
            raise Refused('Is I the imaginary unit? Then write i. For a constant please take another letter.')
        if v == 'i' and v != c.var:
            c.used.add('i')
            return ('c', 'I')
        if re.fullmatch(r'C_?\d+', v):
            raise Refused('%s is the name of a free constant in the answers. Please take another letter.' % v)
        if v == c.var:
            return ('v', v)
        r = self.switch(v, g)
        if r:
            return r
        if v == 'd':
            n = self.peek()
            if n[0] == 'name':
                raise Refused('I cannot read "d %s".' % n[1])
        if self.isop('(', '['):
            j = self.close(self.i)
            inner = [t[1] for t in self.t[self.i + 1:j]]
            m = re.fullmatch(r'([JYIKHPQ])_(\w+)', v)
            if m:
                raise Refused('For special functions please use their names, for example besselj(0, x) for J_0(x).')
            if ',' in inner:
                raise Refused('I do not know the function %s.' % v)
            if v == 'y' and not c.unknown:
                raise Refused('An integral with an unknown function cannot be done.')
            if inner == [c.var] and c.var:
                a = self.args()
                c.funcs.add(v)
                return self.marks(('a', v, a))
            if v in ('f', 'F', 'phi') or v in ('g', 'G', 'h', 'H') and len(inner) == 1 and inner[0] in c.unknown:
                c.funcs.add(v)
                return self.marks(('a', v, self.args()))
            if v in ('g', 'G', 'h', 'H') or len(inner) == 1 and inner[0] in c.unknown:
                raise Refused('Is %s a function or a factor? For a factor write %s*(...).' % (v, v))
        if v in c.funcs_known:
            raise Refused('%s stands once with and once without a bracket.' % v)
        if self.peek()[0] in ('prime', 'dot') and self.peek()[2]:
            raise Refused('A prime stands in a place where I cannot read it.')
        c.params.setdefault(v, None)
        return ('v', v)

    def switch(self, v, g):
        """u(t - 2), H(t - pi/2), 1(t - a), u_2(t): the unit step. A letter that could also be a factor is asked back, never guessed in silence"""
        c = self.c
        if not self.isop('(', '[') or not c.var or c.exact or v in c.given:
            return None
        m = re.fullmatch(r'(u|H|U|theta|Theta)(_?)([A-Za-z0-9]+)', v)
        name = m.group(1) if m and v not in GREEK else v
        if name not in STEP + PULSE + MAYBE + ('1',) and name not in PLAIN:
            return None
        glued, at = self.peek()[2], self.i
        inner = self.t[at + 1:self.close(at)]
        there = [t[1] for t in inner]
        if c.var not in there and not (v == '1' and set(there) & c.unknown):
            return None
        if any(t[1] in c.unknown or t[0] in ('prime', 'dot', 'ord', 'leib', 'dl') for t in inner):
            if name in ('H', '1') or name in PULSE:
                raise self.unsure(v, inner)
            return None
        a = self.args()
        back = self.i
        self.i = at
        if len(a) != 1:
            return None
        a, bare = a[0], a[0] == ('v', c.var)
        fits = line(a, c.var)
        if name in PULSE:
            raise Refused(IMPULSE)
        if name in PLAIN:
            if not bare:
                c.said.append('%s(%s) is read as the product %s*(%s).' % (v, say(a), v, say(a)))
            return None
        if name in MAYBE:
            if bare or not fits or not glued:
                return None
            raise self.unsure(v, inner, a)
        if m and m.group(3):
            if not bare or not glued:
                raise self.unsure(v, inner, a)
            if v in c.funcs or not m.group(2):
                return None
            q = ('n', Fraction(0)) if m.group(3) == '0' else Expr(pieces(tokens(m.group(3))), c).all()
            a = ('+', a, ('-', q)) if q != ('n', Fraction(0)) else a
        elif bare:
            if v in ('u', 'U') and v not in c.stepped:           # any input; the general answer holds for the step too
                return None
        elif not fits or not glued or v == '1' and (c.var != 't' or fits[0] != 1):
            raise self.unsure(v, inner, a)
        elif c.var != 't' and v != 'H':
            c.doubt.append((v, say(a)))
        self.i = back
        self.bare = None
        c.letters.add(v)
        c.steps['%s(%s)' % (name, say(a))] = (a, v)
        return ('f', 'heaviside', [a], name)

    def unsure(self, v, inner, a=None):
        s = say(a) if a else ''.join(show(t) for t in inner)
        return Refused('Do you mean the unit step %s(%s) or the product %s*(%s)? Please write heaviside(%s) for the step, or %s*(%s) with a star for the product.' % (v, s, v, s, s, v, s), ask=(v, s))

    def marks(self, b):
        if self.peek()[0] == 'prime' and self.peek()[2]:
            raise Refused('Derivatives of a given function are not read here.')
        return b

    def orders_list(self):
        """x, 2) or x, x) behind an opened bracket"""
        n = 0
        while True:
            t = self.take()
            if t[0] == 'num' and n and t[1].isdigit():
                n += int(t[1]) - 1
            elif t[0] == 'name' and t[1] == self.c.var:
                n += 1
            else:
                raise Refused('I cannot read this derivative.')
            if not self.isop(','):
                break
            self.take()
        self.need(')')
        return n

    def applied(self, b):
        """y(x): the bracket is only the variable; y(1 - y): a product"""
        c = self.c
        if not self.isop('(', '['):
            return b
        j = self.close(self.i)
        inner = self.t[self.i + 1:j]
        names = {t[1] for t in inner if t[0] == 'name'}
        if len(inner) == 1 and inner[0][1] == c.var:
            self.i = j + 1
            return b
        if names & c.unknown or any(t[0] in ('prime', 'leib', 'dl') for t in inner) or b[0] == 'D' and len(inner) > 1 and c.var in names or c.exact and len(inner) > 1:
            return b
        if any(is_func(t) for t in inner) and len(inner) > 1:
            return b
        if c.var in names and (not self.peek()[2] or any(t[0] == 'op' and t[1] not in '+-' for t in inner) or sum(t[0] in ('name', 'num') for t in inner) > 2):
            return b                                            # y (1 + x), y(x^2 + 1): only y(x - 1) can mean a place
        what = ''.join(show(t) for t in inner)
        raise Refused('%s(%s) can be the value of %s at %s or a product. For a product write %s*(%s).' % (b[1], what, b[1], what, b[1], what))

    def function(self):
        c = self.c
        _, v, g, at = self.take()
        at_ = self.i + 1
        f = FUNCS.get(v) or CAPITAL[v]
        if f == 'piecewise':
            return self.cases()
        base = None
        if f == 'log' and self.isop('_'):
            self.take()
            base = self.simple()
        p = None
        if self.isop('^'):
            self.take()
            neg = False
            while self.isop('-'):
                self.take()
                neg = not neg
            p = self.simple()
            if p[0] == '-':
                neg, p = not neg, p[1]
            if neg and p == ('n', Fraction(1)):
                if 'a' + f not in FUNCS:
                    raise Refused('%s^(-1) is not clear.' % v)
                f, p = 'a' + f, None
            elif neg:
                raise Refused('Please write a negative power of %s as (%s(x))^(-2).' % (v, v))
        if self.isop('(', '['):
            a = self.args()
            self.bare = None
            if self.peek()[0] == 'prime' and self.peek()[2]:
                raise Refused('A prime stands in a place where I cannot read it.')
        else:
            if f not in WITHOUT:
                raise Refused('Please write %s with brackets.' % v)
            a = [self.argument(v, f)]
        want = {'besselj': 2, 'bessely': 2, 'besseli': 2, 'besselk': 2, 'polylog': 2, 'beta': 2, 'legendrep': 2, 'legendreq': 2, 'hermite': 2, 'laguerre': 3, 'chebyshevt': 2, 'chebyshevu': 2,
                'hyp2f1': 4, 'hyp1f1': 3, 'hyperu': 3, 'ellipf': 2, 'ellipeinc': 2, 'min': 2, 'max': 2}.get(f, 1)
        if f == 'log' and len(a) == 2 and base is None:
            raise Refused('A logarithm with two entries is not clear. Please write log(x)/log(b).')
        if len(a) != want and not (f in ('zeta', 'lambertw') and len(a) == 2):
            raise Refused('%s needs %s in its bracket.' % (v, 'one entry' if want == 1 else '%d entries' % want))
        c.used.add(f if f != 'log' or v.lower() == 'ln' else 'log')
        if f == 'log10' or f == 'log2':
            f, base = 'log', ('n', Fraction(10 if f == 'log10' else 2))
        if f == 'cbrt':
            r = ('^', a[0], ('/', ('n', Fraction(1)), ('n', Fraction(3))))
        elif f == 'gamma' and v == 'gamma':
            r = ('f', 'gamma', a)
        else:
            r = ('f', f, a)
        if f == 'heaviside':
            c.steps['H(%s)' % say(a[0])] = (a[0], None)
            r = (*r, 'H')
        if base is not None:
            r = ('/', r, ('f', 'log', [base]))
        return ('^', r, p) if p is not None else r

    def cases(self):
        """piecewise(value, condition, .., other value), also with the condition first or with inner brackets"""
        c = self.c
        if not self.isop('(', '['):
            raise Refused('Please write piecewise(0, t < 2, 3, t > 2).')
        j = self.close(self.i)
        flat = []

        def items(a, b):
            k, s = 0, a
            for i in range(a, b + 1):
                if i == b or self.t[i] [0] == 'op' and self.t[i][1] == ',' and k == 0:
                    q = self.t[s:i]
                    s = i + 1
                    if q and q[0][0] == 'op' and q[0][1] in '([{' and Expr(q, c).close(0) == len(q) - 1 and any(t[1] == ',' for t in q):
                        items(s - 1 - len(q) + 1, i - 1)
                    elif q:
                        flat.append(q)
                elif self.t[i][0] == 'op':
                    k += (self.t[i][1] in '([{') - (self.t[i][1] in ')]}')
        items(self.i + 1, j)
        self.i = j + 1
        cond = lambda q: any(t[0] == 'op' and t[1] in '<>' for t in q)
        rows, rest = [], None
        while flat:
            a = flat.pop(0)
            if not flat:
                rest = a
            elif cond(a) != cond(flat[0]):
                b = flat.pop(0)
                rows.append((b, a) if cond(a) else (a, b))
            elif len(flat) == 1 and flat[0][0][1] == '&':
                rest = a
                flat.pop()
            else:
                raise Refused('I cannot read the pieces. Please write piecewise(0, t < 2, 3, t > 2).')
        if not rows:
            raise Refused('I see no condition in piecewise. Please write piecewise(0, t < 2, 3, t > 2).')
        return pieces_of([(Expr(a, c).all(), interval(b, c)) for a, b in rows], None if rest is None else Expr(rest, c).all(), c)

    def argument(self, v, f):
        """sin 2x, sin x, sin omega t: what stands beside a function without brackets"""
        c = self.c
        neg = False
        while self.isop('-'):
            self.take()
            neg = not neg
        t = self.peek()
        if t[0] == 'num' and t[2] and self.peek(1)[0] is not None and not self.peek(1)[2] and self.peek(1)[0] == 'name' and not is_func(self.peek(1)):
            raise Refused('It is not clear whether the %s after %s is a power. Please use brackets.' % (t[1], v))
        o, hasvar, last = [], False, None
        while True:
            t = self.peek()
            n = t[1] if t[0] == 'name' else None
            if t[0] == 'num' and not o or t[0] == 'name' and not is_func(t) and not (n == 'e' and o):
                if o and (n in c.unknown and self.peek(1)[0] in ('prime', 'dot', 'ord')):
                    break
                if o and not t[2] and hasvar:
                    raise Refused('It is not clear how far %s reaches. Please put its argument in brackets.' % v)
                if f in ('sqrt', 'cbrt') and o:
                    raise Refused('It is not clear how far the root reaches. Please write sqrt(...).')
                if t[0] == 'num':
                    b = self.number()
                else:
                    if self.isop('(', '[', k=1) and (n not in c.unknown or self.peek(2)[1] != c.var):
                        raise Refused('It is not clear how far %s reaches. Please put its argument in brackets.' % v)
                    b = self.name(False)
                    hasvar = hasvar or n == c.var or n in c.unknown
                if self.isop('^'):
                    b = ('^', b, self.exponent(b, self.i))
                o.append(b)
                last = t
                continue
            if t[0] == 'num':
                raise Refused('A number stands directly after a letter behind %s. Please use brackets.' % v)
            if t[0] == 'op' and t[1] in ('(', '[', '|') and not (t[1] == '|' and self.bars):
                if not o and t[1] == '|':
                    o.append(self.atom())
                    hasvar = True
                    continue
                raise Refused('It is not clear how far %s reaches. Please put its argument in brackets.' % v)
            break
        if not o:
            raise Refused('%s has no argument.' % v)
        self.bare = (v, not hasvar)
        r = o[0] if len(o) == 1 else ('*', *o)
        return ('-', r) if neg else r


def say(e):
    """a tree in short words, for notes: t - pi/2"""
    k = e[0]
    if k == '+':
        s = say(e[1])
        for a in e[2:]:
            s += ' - ' + (say(a[1]) if a[1][0] not in ('+', '-') else '(%s)' % say(a[1])) if a[0] == '-' else ' + ' + say(a)
        return s
    b = lambda a, more=(): '(%s)' % say(a) if a[0] in ('+', '-', *more) or a[0] == 'n' and a[1].denominator > 1 and more else say(a)
    if k == '-':
        return '-' + b(e[1])
    if k == '*':
        return '*'.join(b(a, ('/',)) if i else b(a) for i, a in enumerate(e[1:]))
    if k == '/':
        return b(e[1]) + '/' + b(e[2], ('*', '/'))
    if k == '^':
        return b(e[1], ('*', '/', '^')) + '^' + b(e[2], ('*', '/', '^'))
    if k == 'n':
        return str(e[1])
    if k == 'c':
        return {'E': 'e', 'I': 'i'}.get(e[1], e[1])
    if k in ('v', 'y'):
        return e[1]
    if k in ('f', 'a'):
        return '%s(%s)' % (e[1] if e[1] != 'heaviside' else e[3], ', '.join(say(a) for a in e[2]))
    return text(e, '')


def line(e, x):
    """(slope, rest) in numbers when e is a straight line in x (other letters get numbers), else None"""
    if x not in names_in(e) and e != ('v', x):
        return None
    env = lambda t: lambda n: t if n == x else .37 + sum(map(ord, n)) % 97 / 13
    v = [value(e, env(t)) for t in (0.0, 1.0, 2.0, 3.7)]
    if None in v or any(isinstance(q, complex) for q in v):
        return None
    a, big = v[1] - v[0], max(map(abs, v)) + 1
    return (a, v[0]) if abs(a) > 1e-9 * big and all(abs(v[0] + a * t - q) < 1e-9 * big for t, q in ((2.0, v[2]), (3.7, v[3]))) else None


def interval(t, c):
    """tokens of t < 2, 1 < t < 3, t > 1 and t < 3 -> (low, high) with None for an open side"""
    lo = hi = None
    parts, a = [], 0
    for i, q in enumerate(t):
        if q[1] == '&':
            parts.append(t[a:i])
            a = i + 1
    parts.append(t[a:])
    for q in parts:
        s = [i for i, r in enumerate(q) if r[0] == 'op' and r[1] in '<>']
        e = [q[a:b] for a, b in zip([0] + [i + 1 for i in s], s + [len(q)])]
        at = [i for i, r in enumerate(e) if len(r) == 1 and r[0][1] == c.var]
        if not s or len(at) != 1 or len(s) > 2 or len(s) == 2 and (at != [1] or q[s[0]][1] != q[s[1]][1]):
            raise Refused('I cannot read this condition. Please write it like %s < 2 or 1 < %s < 3.' % (c.var, c.var))
        for i, r in enumerate(e):
            if i == at[0]:
                continue
            w = Expr(r, c).all()
            if c.var in names_in(w) or has(w, ('y', 'D', 'd')):
                raise Refused('I cannot read this condition. Please write it like %s < 2 or 1 < %s < 3.' % (c.var, c.var))
            above = (q[s[0]][1] == '<') == (i > at[0])
            if w in (('c', 'oo'), ('-', ('c', 'oo'))):
                continue
            if (hi if above else lo) is not None:
                raise Refused('I cannot read this condition. Please write it like %s < 2 or 1 < %s < 3.' % (c.var, c.var))
            lo, hi = (lo, w) if above else (w, hi)
    return lo, hi


def value(e, env=None):
    """a tree without letters as a number, else None; env: number of a letter"""
    try:
        k = e[0]
        if k == 'v' and env:
            return env(e[1])
        if k == 'n':
            return float(e[1])
        if k == 'c':
            return {'pi': 3.141592653589793, 'E': 2.718281828459045}[e[1]]
        v = [value(a, env) for a in (e[2] if k == 'f' else e[1:])]
        if k == '+':
            return sum(v)
        if k == '-':
            return -v[0]
        if k == '*':
            r = 1.0
            for a in v:
                r *= a
            return r
        return v[0] / v[1] if k == '/' else v[0] ** v[1] if k == '^' else v[0] ** .5 if k == 'f' and e[1] == 'sqrt' else getattr(math, e[1])(v[0]) if k == 'f' and e[1] in ('exp', 'log', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'atan') and len(v) == 1 else None
    except (KeyError, TypeError, ZeroDivisionError, OverflowError, IndexError, ValueError):
        return None


def pieces_of(rows, rest, c):
    """('pw', [(value, low, high), ..]) from left to right without holes; what is not given is asked for or, before the first piece, said"""
    same = lambda a, b: a == b or a is not None and b is not None and value(a) is not None and value(b) is not None and abs(value(a) - value(b)) < 1e-12
    key = [(None if i[0] is None else value(i[0]), None if i[1] is None else value(i[1])) for _, i in rows]
    x = c.var
    if all((k[0] is not None or i[0] is None) and (k[1] is not None or i[1] is None) for k, (_, i) in zip(key, rows)):
        done, o = [], []                                        # numbers: the first condition that fits counts
        ends = sorted({v for k in key for v in k if v is not None})
        tree = {v: t for k, (_, i) in zip(key, rows) for v, t in zip(k, i) if v is not None}
        cells = list(zip([None] + ends, ends + [None]))
        for a, b in cells:
            hit = next((v for (l, h), (v, _) in zip(key, rows) if (l is None or a is not None and a >= l) and (h is None or b is not None and b <= h)), rest)
            done.append([hit, a, b])
        if done[0][0] is None:
            c.said.append('Nothing is given for %s < %s; the rule of the first piece is continued there.' % (x, plain_text(tree[done[0][2]])))
            done[0][0] = done[1][0]
        if done[-1][0] is None:
            raise Refused('What holds for %s > %s? Please give that piece too, for example "0 otherwise".' % (x, plain_text(tree[done[-1][1]])))
        for v, a, b in done:
            if v is None:
                raise Refused('Nothing is given between %s = %s and %s.' % (x, plain_text(tree[a]), plain_text(tree[b])))
            if o and o[-1][0] == v:
                o[-1][2] = b
            else:
                o.append([v, a, b])
        o = [[v, None if a is None else tree[a], None if b is None else tree[b]] for v, a, b in o]
        return ('pw', o) if len(o) > 1 else o[0][0]
    R = [(v, *i) for v, i in rows]                              # letters: each piece must begin where another ends
    if len(R) > 1 and all(r[1] is None for r in R):             # t < a, t < b, ..: the first condition that fits counts
        R = [(v, None if not i else R[i - 1][2], h) for i, (v, _, h) in enumerate(R)]
    first = [r for r in R if r[1] is None]
    if not first and rest is not None and len([r for r in R if not any(same(r[1], q[2]) for q in R)]) == 1:
        r = [r for r in R if not any(same(r[1], q[2]) for q in R)][0]
        first = [(rest, None, r[1])]
    o = first[:1]
    left = [r for r in R if r not in o]
    while o and o[-1][2] is not None:
        n = [r for r in left if same(r[1], o[-1][2])]
        if not n:
            if left or rest is None:
                break
            n = [(rest, o[-1][2], None)]
        else:
            left.remove(n[0])
        o.append(n[0])
    if not o or left or o[-1][2] is not None:
        raise Refused('I cannot put the pieces in order. Please let each piece begin where the one before it ends.')
    B = [say(r[1]) for r in o[1:]]
    if len(B) > 1:                                              # the order of letters is an assumption
        c.said.append('The places are taken in this order: %s.' % ' < '.join(B))
        c.other.append((' < '.join(B), None, None))
    return ('pw', [list(r) for r in o])


def plain_text(e):
    s = strip(text(e, ''))
    return s


def is_func(t):
    return t[0] == 'name' and (t[1] in FUNCS or t[1] in CAPITAL) and t[1] not in ('beta', 'gamma', 'zeta') or t[0] == 'name' and t[1] in ('diff', 'Diff', 'Derivative')


def clean(n):
    return n.replace('\ue007', '').replace('\ue008', '').strip()


def show(t):
    if t[0] == 'leib':
        u, x, n = t[1].split(':')
        return 'd%s/d%s' % (clean(u), clean(x)) if n == '1' else 'd^%s%s/d%s^%s' % (n, clean(u), clean(x), n)
    if t[0] == 'dl':
        return 'd' + t[1]
    if t[0] == 'oper':
        return 'd/d' + clean(t[1].split(':')[0])
    if t[0] == 'dot':
        return "'"
    return str(t[1]).replace('#', '')


def mul(a, b):
    x = a[1:] if a[0] == '*' else (a,)
    y = b[1:] if b[0] == '*' else (b,)
    return ('*', *x, *y)


# ---------------------------------------------------------------- the writers
def names_in(e, kinds=('v',)):
    o = set()
    for a in e[1:] if isinstance(e, tuple) else e:
        if isinstance(a, (tuple, list)):
            o |= names_in(a, kinds)
    if isinstance(e, tuple) and e[0] in kinds:
        o.add(e[1])
    return o


def has(e, kinds):
    return isinstance(e, tuple) and e[0] in kinds or isinstance(e, (tuple, list)) and any(has(a, kinds) for a in e if isinstance(a, (tuple, list)))


def safe(n):
    return SAFE.get(n, n)


def text(e, x):
    """the tree in the language of SPEC section 1; x: the variable"""
    k = e[0]
    t = lambda a: text(a, x)
    if k == 'n':
        return str(e[1]) if e[1].denominator == 1 else '(%s)' % e[1]
    if k in ('v', 'c'):
        return safe(e[1]) if k == 'v' else e[1]
    if k == 'y':
        return '%s(%s)' % (safe(e[1]), safe(x))
    if k == 'D':
        return 'diff(%s(%s),%s%s)' % (safe(e[1]), safe(x), safe(x), ',%d' % e[2] if e[2] > 1 else '')
    if k == 'd':
        return 'diff(%s,%s%s)' % (t(e[1]), safe(x), ',%d' % e[2] if e[2] > 1 else '')
    if k == '+':
        return '(' + ' + '.join(t(a) for a in e[1:]) + ')'
    if k == '-':
        return '(-%s)' % t(e[1]) if e[1][0] in ('^', 'v', 'c', 'y', 'D', 'f', 'n') else '(-(%s))' % t(e[1])
    if k == '*':
        return '(' + '*'.join(t(a) for a in e[1:]) + ')'
    if k == '/':
        return '(%s/%s)' % (t(e[1]), t(e[2]) if e[2][0] != 'n' or e[2][1].denominator > 1 else '%s' % e[2][1])
    if k == '^':
        return '(%s)^(%s)' % (t(e[1]), t(e[2])) if e[1] != ('c', 'E') else 'exp(%s)' % t(e[2])
    if k == 'f' and e[1] == 'heaviside':                        # the language has no name for the step; sign is what the solver knows best
        a = e[2][0]
        shift = a[0] == '+' and len(a) == 3 and a[2][0] == '-'
        return '((1 + sign(%s))/2)' % ('%s - %s' % (t(a[1]), t(a[2][1])) if shift else strip(t(a)))
    if k == 'pw':
        zero = ('n', Fraction(0))
        o = [t(e[1][0][0])] if e[1][0][0] != zero else []
        for (a, _, _), (b, l, _) in zip(e[1], e[1][1:]):
            d = t(b) if a == zero else '(-%s)' % t(a) if b == zero else '(%s - %s)' % (t(b), t(a))
            o.append('%s*(1 + sign(%s))/2' % (d, safe(x) if l == zero else '%s - %s' % (safe(x), t(l))))
        return '(' + ' + '.join(o) + ')'
    if k == 'f' or k == 'a':
        return '%s(%s)' % (e[1], ', '.join(t(a) for a in e[2]))
    raise Refused('A differential stands in a place where I cannot read it.')


TEXF = {'asin': r'\arcsin', 'acos': r'\arccos', 'atan': r'\arctan', 'log': r'\ln', 'exp': r'\exp', 'sin': r'\sin', 'cos': r'\cos', 'tan': r'\tan', 'cot': r'\cot', 'sec': r'\sec', 'csc': r'\csc',
        'sinh': r'\sinh', 'cosh': r'\cosh', 'tanh': r'\tanh', 'coth': r'\coth', 'gamma': r'\Gamma', 'min': r'\min', 'max': r'\max', 'zeta': r'\zeta', 'beta': r'\mathrm{B}'}
for _n, _t in (('acot', 'arccot'), ('asec', 'arcsec'), ('acsc', 'arccsc'), ('asinh', 'arsinh'), ('acosh', 'arcosh'), ('atanh', 'artanh'), ('acoth', 'arcoth'), ('asech', 'arsech'), ('acsch', 'arcsch')):
    TEXF[_n] = r'\operatorname{%s}' % _t
SHOWN = {v: k for k, v in SAFE.items()}


def texname(n):
    n = SHOWN.get(n, n)
    m = re.fullmatch(r'([A-Za-z]+?)_?(\d+)', n) or re.fullmatch(r'([A-Za-z]+)_(\w+)', n)
    a, b = (m.group(1), m.group(2)) if m else (n, None)
    a = '\\' + a if a in GREEK and a not in ('omicron',) else a if len(a) == 1 else r'\mathit{%s}' % a
    return a if b is None else '%s_{%s}' % (a, b.replace('_', r'\_'))


def tex(e, x, up=0):
    """TeX of a tree, in the order in which it was typed. up: 0 sum, 1 factor, 2 base of a power"""
    k = e[0]

    def br(s, p):
        return r'\left(%s\right)' % s if up > p else s
    if k == 'n':
        q = e[1]
        return str(q) if q.denominator == 1 else br(r'\frac{%d}{%d}' % (q.numerator, q.denominator), 1)
    if k == 'v':
        return texname(e[1])
    if k == 'c':
        return {'pi': r'\pi', 'E': 'e', 'I': 'i', 'oo': r'\infty'}[e[1]]
    if k == 'dl':
        return r'\,d' + texname(e[1])
    if k == 'y':
        return texname(e[1])
    if k == 'D':
        y, n = texname(e[1]), e[2]
        if e[3] == 'd':
            return br(r'\frac{d%s%s}{d%s%s}' % ('^{%d}' % n if n > 1 else '', y, texname(x), '^{%d}' % n if n > 1 else ''), 1)
        if e[3] == 'dot' and n < 4:
            return br(r'\%sot{%s}' % ('d' * n, y), 1)
        return br(y + ("'" * n if n < 4 else '^{(%d)}' % n), 1)
    if k == 'd':
        return br(r'\left(%s\right)%s' % (tex(e[1], x), "'" * e[2] if e[2] < 4 else '^{(%d)}' % e[2]), 1)
    if k == '+':
        s = tex(e[1], x)
        for a in e[2:]:
            s += ' - ' + tex(a[1], x, 1) if a[0] == '-' else ' + ' + tex(a, x)
        return br(s, 0)
    if k == '-':
        return br('-' + tex(e[1], x, 1), 0)
    if k == '*':
        o = []
        for i, a in enumerate(e[1:]):
            s = tex(a, x, 1)
            if i and (re.match(r'[0-9]', s) or s.startswith(r'\frac') and re.search(r'(\d|\})$', o[-1]) and not o[-1].endswith(r'\right)')):
                o.append(r'\cdot ')
            elif i and (a[0] == 'f' or e[i][0] == 'f') and not s.startswith(r'\left'):
                o.append(r'\, ')
            elif i:
                o.append(' ')
            o.append(s)
        return br(''.join(o), 1)
    if k == '/':
        return br(r'\frac{%s}{%s}' % (tex(e[1], x), tex(e[2], x)), 1)
    if k == '^':
        b, p = e[1], e[2]
        if b[0] == 'f' and b[1] in TEXF and b[1] not in ('exp', 'gamma', 'zeta', 'beta') and p[0] == 'n' and p[1].denominator == 1:
            return br(TEXF[b[1]] + '^{%s}' % p[1] + r'\left(%s\right)' % tex(b[2][0], x), 2)
        s = tex(b, x, 2)
        if b[0] == '^' or b[0] == 'f' and b[1] in ('sqrt',) or b[0] == 'n' and b[1] < 0:
            s = r'\left(%s\right)' % s
        return br('%s^{%s}' % (s, tex(p, x)), 2)
    if k == 'pw':
        v = texname(x)
        o = []
        for i, (a, l, h) in enumerate(e[1]):
            c = '%s < %s' % (v, tex(h, x)) if l is None else '%s > %s' % (v, tex(l, x)) if h is None else '%s < %s < %s' % (tex(l, x), v, tex(h, x))
            o.append(r'%s & %s' % (tex(a, x), c))
        return br(r'\begin{cases} ' + r' \\ '.join(o) + r' \end{cases}', 0)
    if k in ('f', 'a'):
        a = [tex(q, x) for q in e[2]]
        if e[1] == 'heaviside':
            return br(r'%s\left(%s\right)' % (texname(e[3]) if len(e) > 3 else 'H', a[0]), 2)
        if e[1] == 'sqrt':
            return r'\sqrt{%s}' % a[0]
        if e[1] == 'abs':
            return r'\left|%s\right|' % a[0]
        if e[1] in ('floor', 'ceiling'):
            return (r'\left\lfloor{%s}\right\rfloor' if e[1] == 'floor' else r'\left\lceil{%s}\right\rceil') % a[0]
        n = texname(e[1]) if k == 'a' else TEXF.get(e[1], r'\operatorname{%s}' % e[1])
        return br(r'%s\left(%s\right)' % (n, ', '.join(a)), 2)
    raise ValueError(k)


TALL = re.compile(r'\\(frac|int|sqrt|begin|left|right|sum)')


def slim(s):
    """plain brackets where nothing tall stands inside: \\left(x \\right) -> (x), \\sin{(x)} -> \\sin(x)"""
    i = 0
    while True:
        i = s.find(r'\left(', i)
        if i < 0:
            break
        k, j = 0, i
        while True:
            m = re.compile(r'\\(left|right)(?![A-Za-z])').search(s, j)
            if not m:
                return s
            k += 1 if m.group(1) == 'left' else -1
            j = m.end()
            if k == 0:
                break
        inner = s[i + 6:m.start()]
        if s[j] != ')' or TALL.search(re.sub(r'\^\{[^{}]*\}', '', inner)) and not (TALL.search(inner) is None):
            i += 6
            continue
        a, b = i, j + 1
        if s[a - 1:a] == '{' and s[b:b + 1] == '}' and re.search(r'\\[A-Za-z]+(\{[A-Za-z]+\})?(\^\{\d+\})?$', s[:a - 1]):
            a, b = a - 1, b + 1
        s = s[:a] + '(' + inner.strip() + ')' + s[b:]
    return s


# ---------------------------------------------------------------- the whole text
class Ctx:
    def __init__(self, unknown=(), var=None, orders=(), exact=False):
        self.unknown, self.var, self.orders, self.exact = set(unknown), var, set(orders), exact
        self.params, self.funcs, self.used, self.funcs_known = {}, set(), set(), set()
        self.steps, self.said, self.given, self.stepped = {}, [], {}, set()
        self.value = False                                      # inside the right side of a start value: v0, y1 are names there
        self.other = []                                        # further doubts: (what is assumed, the other meaning or None, name)
        self.doubt, self.letters = [], set()                    # readings that are likely but not sure; letters that stand for the unit step         # names read as the unit step; sentences about pieces; f(t) = .. given beside the equation


LEAD = re.compile(r'''^\s*(?:(?:\(?\d{1,2}|\(?[a-z])[.)]\s+)?(?:please\s+)?(?:(?:solve|find|compute|calculate|evaluate|determine|work\s+out|what\s+is|let)\b\s*)?(?:the\s+)?(?:following\s+)?
(?:(?:general|particular)\s+)?(?:solutions?\s+(?:of|to|for)\s+)?(?:the\s+)?(?:following\s+)?(?:(?:first|second|third)[- ]order\s+)?(?:linear\s+)?
(?:(?:ordinary\s+)?(?:differential\s+equations?|initial\s+value\s+problem|equations?|plugback?|ivp|system(?:\s+of\s+(?:differential\s+)?equations)?)\b)?\s*(?::|of\b|\bfor\b)?\s*''', re.X | re.I)
INT = re.compile(r'^\s*(?:the\s+)?(?:indefinite\s+|definite\s+)?(?:(?:int|integral|integrate|antiderivative|primitive)(?![A-Za-z])|Integrate(?=\s*[\[(]))\s*(?:of\s+)?(?:the\s+function\s+)?', re.I)
SPLIT = re.compile(r'\b(?:and|with|where|given(?:\s+that)?|subject\s+to|such\s+that|if|for|when)\b(?:\s+(?:initial|start|starting|boundary)\s+(?:conditions?|values?))?\s*:?')


def cut(s):
    """statements between ; , and words like "with" outside of brackets"""
    o, k, a, i = [], 0, 0, 0
    while i < len(s):
        c = s[i]
        if c in '([{':
            k += 1
        elif c in ')]}':
            k -= 1
        elif k <= 0 and c in ',;':
            if c == ',' and re.match(r'\d,\d', s[max(0, i - 1):i + 2]) and not re.match(r'\d+\s*[(*]', s[i + 1:]):
                raise Refused('Please write decimals with a point, not with a comma.')
            o.append(s[a:i])
            a = i + 1
        elif k <= 0 and c.isalpha() and (i == 0 or not s[i - 1].isalnum()):
            m = SPLIT.match(s, i)
            if m:
                o.append(s[a:i])
                a = i = m.end()
                continue
        i += 1
    o.append(s[a:])
    return [re.sub(r"(?<![.])\.\s*$", '', q).strip() for q in o if q.strip(' .')]


CHARS = {n: ''.join(c for c, m in GREEK_CHARS.items() if m == n) for n in GREEK}


def respell(typed, v, how):
    """the typed text with letter v before a bracket spelled as a product (v*(..)) or as heaviside(..)"""
    n, _, sub = v.partition('_')
    form = r'(?:\\(?:var)?%s(?![A-Za-z])%s|(?<![A-Za-z\\])%s)' % (n, ''.join('|' + c for c in CHARS[n]), n) if n in GREEK else r'(?<![A-Za-z0-9.\\])%s' % re.escape(n)
    if n not in GREEK:
        form = r'(?:\\(?:mathcal|mathrm|mathbf|mathbb|mathscr|mathsf|operatorname)\s*\*?\s*\{\s*%s\s*\}|%s)' % (re.escape(n), form)
    if sub:
        form += r'\s*_\s*\{?\s*%s\s*\}?' % re.escape(sub)
    return re.sub('(' + form + r')\s*(?=(?:\\left|\\[bB]igg?l?)?\s*[(\[])', lambda m: m.group(1).rstrip() + '*' if how == 'product' else 'heaviside', typed)


def readable(typed):
    try:
        return _read(typed)
    except (Refused, RecursionError):
        return None


def read(typed):
    """a Reading or Refused. When the unit step and a product are both possible, .choices holds both spellings of the whole text, each tested to be readable"""
    try:
        r = _read(typed)
    except Refused as e:
        if e.ask and e.ask[0] == '/':
            for p in (r'\1(\2)/\3', r'\1(\2/\3)'):
                t = re.sub(r'(\\?%s)\s*([A-Za-z0-9.^]+)\s*/\s*([A-Za-z0-9.]+(?:\^[A-Za-z0-9.]+)?)' % re.escape(e.ask[1]), p, typed)
                if t != typed and readable(t):
                    e.choices.append((t, t))
        elif e.ask and e.ask[0] == 'var':                      # y' = r y: d/dr, or d/dx with a constant r
            _, u, v = e.ask
            for w, say_ in ((v, '%s is the variable' % v), ('t' if u != 'y' else 'x', '%s is a constant' % v)):
                t = re.sub(r"(?<![A-Za-z_\\\\])%s('+)(?!\s*\()" % re.escape(u), lambda m: ' d%s/d%s ' % (u, w) if len(m.group(1)) == 1 else ' d^%d%s/d%s^%d ' % (len(m.group(1)), u, w, len(m.group(1))), typed).strip()
                if t != typed and readable(t):
                    e.choices.append((say_, t))
        elif e.ask:
            v, a = e.ask
            for how, say_ in (('step', 'the unit step %s(%s)' % (v, a)), ('product', 'the product %s*(%s)' % (v, a))):
                t = respell(typed, v, how)
                if t != typed and readable(t):
                    e.choices.append((say_, t))
        raise
    if r.doubt:
        for v, a in r.asks:
            t = respell(typed, v, 'product')
            if t != typed and readable(t):
                r.choices.append(('the product %s*(%s)' % (v, a), t))
        for _, say_, a in r.other:
            t = re.sub(r'(?<![A-Za-z_\\])%s(?![A-Za-z(\[])' % a, lambda m: a[0] + '*' + a[1:], typed) if a else typed
            if t != typed and readable(t):
                r.choices.append((say_, t))
    return r


def _read(typed):
    if not typed or not typed.strip():
        raise Refused('Nothing is typed yet.')
    s = typed.strip()
    m = LEAD.match(s)
    if m and m.end() and not re.match(r'\s*$', s[m.end():]):
        s = s[m.end():]
    s = plain(s)
    s = re.sub(r'\s*=\s*\?\s*$|\s*\?\s*$', '', s)
    m = INT.match(s)
    if m:
        return integral(s[m.end():])
    s = re.sub(r"\s+for\s+[A-Za-z](?:\s*\(\s*[A-Za-z]\s*\))?\s*$", '', s)
    if re.search(r'(?<![A-Za-z])int(?![A-Za-z])', s):
        raise Refused('An integral must stand at the beginning and alone: int x*exp(x) dx.')
    return equation(s)


def notes(c, unknown=True):
    o = []
    if c.unknown:
        u = sorted(c.unknown)
        o.append('%s %s of %s.' % (', '.join(SHOWN.get(a, a) for a in u), 'is the unknown, a function' if len(u) == 1 else 'are the unknowns, functions', c.var))
    if c.funcs:
        o.append('%s can be any function.' % ', '.join(sorted(c.funcs)) if len(c.funcs) == 1 else '%s can be any functions.' % ', '.join(sorted(c.funcs)))
    p = sorted(c.params)
    if p:
        o.append('%s %s.' % (', '.join(p), 'is a constant' if len(p) == 1 else 'are constants'))
    for k, (n, (a, q)) in enumerate(c.steps.items()):
        v = ('v', c.var)
        f = line(a, c.var)
        at = say(a[2][1]) if a[0] == '+' and len(a) == 3 and a[1] == v and a[2][0] == '-' else '0' if a == v else None
        if at is None and f and f[0] == 1 and value(a, lambda t: 0.0 if t == c.var else None) is not None:
            at = say(('n', Fraction(-f[1]).limit_denominator(1000))) if abs(float(Fraction(-f[1]).limit_denominator(1000)) + f[1]) < 1e-12 else None
        w = ['%s %s %s' % (c.var, z, at) for z in '<>'] if at is not None else ['%s %s 0' % (say(a), z) for z in '<>']
        o.append(('%s is the unit step: 0 for %s, 1 for %s.%s' if k else '%s is read as the unit step: 0 for %s and 1 for %s.%s') % (n, *w, ' For a product write %s*(%s).' % (q, say(a)) if q in STEP and not k else ''))
    o += c.said
    if 'e' in c.used:
        o.append("e is Euler's number.")
    if 'i' in c.used:
        o.append('i is the imaginary unit.')
    if 'log' in c.used:
        o.append('log is the natural logarithm.')
    return o


def finish_names(c):
    for v in sorted(c.letters):
        if v in c.params or v in c.funcs:                       # never two readings of one letter in one text
            raise Refused('%s stands for the unit step in one place and for a constant or another function in another. Please write heaviside(..) for the step, or take another letter.' % v)
    if c.funcs & set(c.params):
        raise Refused('%s stands once with and once without a bracket.' % sorted(c.funcs & set(c.params))[0])
    if c.funcs & c.unknown:
        raise Refused('%s is not clear.' % sorted(c.funcs & c.unknown)[0])
    all_ = [safe(n) for n in list(c.params) + sorted(c.unknown) + [c.var]]
    if len(set(all_)) != len(all_):
        raise Refused('Two names are too much alike. Please rename one.')


def doubtful(r, c):
    r.asks, r.other = list(dict.fromkeys(c.doubt)), list(dict.fromkeys(c.other))
    if r.asks or r.other:
        r.doubt = 'This holds if %s.' % ' and '.join(['%s(%s) means the unit step' % q for q in r.asks] + [q[0] for q in r.other])
    return r


# ---------------------------------------------------------------- integrals
def conditions_behind(s):
    """"..dx, a > 0, b > 0" or "..dx with a, b > 0": (the integral, {letter: positive or negative}, TeX, sentences)"""
    ass, shown, said = {}, [], []
    k, cut_ = 0, None
    for m in re.finditer(r'[()\[\]{}]|[,;]|(?<![A-Za-z])(?:with|where|for|if|when|assuming|given)(?![A-Za-z])', s):
        g = m.group()
        k += (g in '([{') - (g in ')]}') if len(g) == 1 else 0
        if k == 0 and g not in '()[]{}' and re.fullmatch(r'[^=()]*[<>][^=()]*', s[m.end():]):
            cut_ = m
            break
    if not cut_:
        return s, ass, shown, said
    wait = []
    for q in re.split(r'[,;]|(?<![A-Za-z])and(?![A-Za-z])', s[cut_.end():]):
        q = q.strip(' .')
        if not q:
            continue
        name = r'(\ue007[A-Za-z]+\ue008|%s|[A-Za-z])((?:_?\d+)?)' % '|'.join(GREEK)
        m = re.fullmatch(name, q)
        if m:
            wait.append(clean(m.group(1)) + m.group(2))
            continue
        m = re.fullmatch(name + r'\s*([<>])\s*(-?\d+(?:\.\d+)?)', q) or re.fullmatch(r'(-?\d+(?:\.\d+)?)\s*([<>])\s*' + name, q)
        if not m:
            raise Refused('I cannot use the condition "%s" behind the integral.' % q.replace('\ue007', '').replace('\ue008', ''))
        g = m.groups()
        n, sg, v = (g[0] + g[1], g[2], g[3]) if g[0][0] not in '-0123456789' else (g[2] + g[3], {'<': '>', '>': '<'}[g[1]], g[0])
        for a in wait + [clean(n)]:
            shown.append('%s %s %s' % (texname(a), sg, v))
            if sg == '>' and float(v) >= 0 or sg == '<' and float(v) <= 0:
                ass[safe(a)] = 'positive' if sg == '>' else 'negative'
            if float(v):
                said.append('The condition %s %s %s is used only as far as %s; compare it with the condition beside the answer.' % (a, sg, v, '%s %s 0' % (a, sg) if safe(a) in ass else 'nothing: it does not fix a sign'))
        wait = []
    if wait:
        raise Refused('I cannot read the condition behind the integral.')
    return s[:cut_.start()].strip(), ass, shown, said


def coefficient(e, names):
    """(tree without differentials or None, {name: its coefficient}); raises when a differential is not a plain factor"""
    k = e[0]
    if k == 'dl':
        return None, {e[1]: ('n', Fraction(1))}
    if not has(e, ('dl',)):
        return e, {}
    if k == '-':
        r, d = coefficient(e[1], names)
        return None if r is None else ('-', r), {n: ('-', a) for n, a in d.items()}
    if k == '+':
        rest, D = [], {}
        for a in e[1:]:
            r, d = coefficient(a, names)
            if r is not None:
                rest.append(r)
            for n, q in d.items():
                D.setdefault(n, []).append(q)
        return None if not rest else ('+', *rest) if len(rest) > 1 else rest[0], {n: q[0] if len(q) == 1 else ('+', *q) for n, q in D.items()}
    if k == '*':
        w = [i for i, a in enumerate(e[1:]) if has(a, ('dl',))]
        if len(w) == 1:
            r, d = coefficient(e[1 + w[0]], names)
            o = [a for i, a in enumerate(e[1:]) if i != w[0]]
            if r is None:
                times = lambda q: (o[0] if len(o) == 1 else ('*', *o)) if q == ('n', Fraction(1)) else mul(o[0] if len(o) == 1 else ('*', *o), q)
                return None, {n: times(q) for n, q in d.items()}
    if k == '/' and not has(e[2], ('dl',)):
        r, d = coefficient(e[1], names)
        if r is None:
            return None, {n: ('/', q, e[2]) for n, q in d.items()}
    raise Refused('I cannot read the differential here.')


def bound(p):
    neg = False
    while p.isop('-', '+'):
        neg ^= p.take()[1] == '-'
    e = p.simple()
    if p.isop('/'):
        p.take()
        e = ('/', e, p.simple())
        if p.peek()[0] == 'name' and p.peek()[2]:
            raise Refused('It is not clear where the upper bound ends. Please use brackets.')
    elif p.peek()[2] and p.peek()[0] in ('name', 'num'):
        raise Refused('It is not clear where the bound ends. Please leave a space or use brackets.')
    return ('-', e) if neg else e


def integral(s):
    lo = hi = None
    if re.search(r'(?<![A-Za-z])int(?![A-Za-z])', s):
        raise Refused('Only one integral at a time.')
    m = re.match(r'^from\s+(\S+)\s+to\s+(\S+)\s+(?:of\s+)?(.*)$', s) or None
    if m:
        lo, hi, s = m.groups()
    else:
        m = re.match(r'^(.*?)\s+(?:from|between)\s+(?:[A-Za-z]\s*=\s*)?(.+?)\s+(?:to|and)\s+(.+)$', s)
        if m:
            s, lo, hi = m.groups()
    s, assume, more, said = conditions_behind(s)
    s = re.sub(r'\s+with\s+respect\s+to\s+([A-Za-z]+)\s*$', lambda m: ' d' + m.group(1), s)
    s = re.sub(r'[.,;\s]+$', '', s)
    t = pieces(tokens(s))
    if not t:
        raise Refused('The integrand is missing.')
    c = Ctx()
    f = None
    if t[0][0] == 'op' and t[0][1] in ('(', '['):                  # int(f, x), int(f, x = 0..1), integrate(f, (x, 0, 1))
        j = Expr(t, c).close(0)
        parts, k, a = [], 0, 1
        for i in range(1, j + 1):
            q = t[i]
            if q[0] == 'op':
                if (q[1] == ',' and k == 0) or i == j:
                    parts.append(t[a:i])
                    a = i + 1
                    continue
                k += (q[1] in '([{') - (q[1] in ')]}')
        if len(parts) > 1:
            if j + 1 < len(t) or lo is not None:
                raise Refused('I cannot read what stands behind the integral.')
            v = parts[1]
            if v and v[0][0] == 'op' and v[0][1] in ('(', '{') and len(parts) == 2:
                inner, k, a, o = v[1:-1], 0, 0, []
                for i, q in enumerate(inner + [('op', ',', True, 0)]):
                    if q[0] == 'op':
                        if q[1] == ',' and k == 0:
                            o.append(inner[a:i])
                            a = i + 1
                        k += (q[1] in '([{') - (q[1] in ')]}')
                parts = [parts[0]] + o
                v = parts[1]
            if not v or v[0][0] != 'name' or is_func(v[0]):
                raise Refused('I cannot read the variable of the integral.')
            c.var = v[0][1]
            p = Expr(parts[0], c)
            f = p.all()
            if len(v) > 1:
                d = [i for i, q in enumerate(v) if q[1] == '..']
                if v[1][1] != '=' or len(d) != 1 or len(parts) != 2:
                    raise Refused('I cannot read the bounds of the integral.')
                lo, hi = Expr(v[2:d[0]], c).all(), Expr(v[d[0] + 1:], c).all()
            elif len(parts) == 4:
                lo, hi = Expr(parts[2], c).all(), Expr(parts[3], c).all()
            elif len(parts) != 2:
                raise Refused('I cannot read the bounds of the integral.')
    dl = [i for i, q in enumerate(t) if q[0] == 'dl']
    if f is None:
        if len(dl) > 1:
            raise Refused('Only integrals over one variable can be done.')
        letters = {q[1] for q in t if q[0] == 'name' and not is_func(q) and q[1] not in ('e', 'pi', 'Pi', 'oo', 'i')}
        implied = False
        if dl:
            c.var = t[dl[0]][1]
        else:
            free = letters & {'x'} or letters & {'t'} or (letters if len(letters) == 1 else set())
            if len(free) != 1:
                raise Refused('Please say over which variable to integrate: end with dx.')
            c.var, implied = free.pop(), True
        p = Expr(t, c)
        if p.isop('_'):
            if lo is not None:
                raise Refused('The bounds stand there twice.')
            p.take()
            lo = bound(p)
            if not p.isop('^'):
                raise Refused('The upper bound is missing.')
            p.take()
            hi = bound(p)
            if p.isop('*'):
                p.take()
        rest = p.t[p.i:]
        if dl and rest and rest[-1][0] == 'dl':
            rest = rest[:-1]
            if rest and rest[-1][0] == 'op' and rest[-1][1] == '*':
                rest = rest[:-1]
            f = Expr(rest, c).all() if rest else ('n', Fraction(1))
        elif dl:
            r, d = coefficient(Expr(rest, c).all(), None)
            if r is not None or len(d) != 1:
                raise Refused('I cannot read what stands behind d%s. The integral must stand alone.' % c.var)
            f = d[c.var]
        else:
            f = Expr(rest, c).all()
    if isinstance(lo, str):
        lo, hi = Expr(pieces(tokens(lo)), c).all(), Expr(pieces(tokens(hi)), c).all()
    if has(f, ('dl',)):
        raise Refused('I cannot read the differential here.')
    if '=' in s and not any(q[1] == '..' for q in t):
        raise Refused('An integral has no equals sign.')
    finish_names(c)
    x = c.var
    p = {'type': 'integral', 'integrand': text(f, x), 'variable': safe(x)}
    n = notes(c)
    if lo is not None:
        if x in names_in(lo) | names_in(hi):
            raise Refused('The bounds must not contain the variable %s.' % x)
        p.update(type='definite', lower=text(lo, x), upper=text(hi, x))
    head = r'\int' + ('' if lo is None else '_{%s}^{%s}' % (tex(lo, x), tex(hi, x)))
    body = tex(f, x)
    shown = r'%s %s \,d%s' % (head, r'\left(%s\right)' % body if f[0] in '+-' and len(f[0]) == 1 else body, texname(x))
    if assume:
        p['assume'] = assume
    return doubtful(Reading(p, [shown] + more, ['The variable is %s.' % x] + n + said, {safe(a): a for a in c.params}, {'f': f, 'lower': lo, 'upper': hi}), c)


# ---------------------------------------------------------------- equations
DVARS = ('s', 'z', 'r', 'u', 'v', 'theta', 'tau', 'xi', 'phi')


def as_equation(s):
    """Eq(a, b) of SymPy -> a = b; Eq(a) -> a = 0"""
    m = re.fullmatch(r'\s*(?:sp\.|sympy\.)?Eq\s*\((.*)\)\s*', s)
    if not m:
        return s
    k, a = 0, m.group(1)
    for i, c in enumerate(a):
        k += (c in '([{') - (c in ')]}')
        if c == ',' and k == 0:
            return a[:i] + ' = ' + a[i + 1:]
    return a + ' = 0'


def equation(s):
    n = r"((?:\ue007[A-Za-z]+\ue008|[A-Za-z](?:_?\d+)?)'*)"
    s = re.sub(n + r"\s*=\s*([^=,;]+?)\s+(?:when|at|if|for)\s+([A-Za-z])\s*=\s*([^=,;]+?)(?=\s*(?:$|[,;]|\sand\s))", lambda m: '%s(%s) = %s' % (m.group(1), m.group(4), m.group(2)), s)
    big, named = re.search(r"(?<![A-Za-z_\\])([A-Z])'", s) or re.search('\ue000([A-Z]):', s), {}
    if big:                                                     # T' = -k(T - Ta): Ta is a name, not T times a
        U0 = big.group(1)

        def one_name(m):
            w = m.group(1)
            if w in ('t', 'x') or U0 + w in FUNCS or U0 + w in CAPITAL or U0 + w in GREEK or split_word(U0 + w) and len(split_word(U0 + w)[0]) > 1:
                return m.group()
            named[U0 + w] = U0 + '_' + w
            return U0 + '_' + w
        s = re.sub(r'(?<![A-Za-z_\\\ue007])%s([a-z]{1,4})(?![A-Za-z(\[])' % U0, one_name, s)
    segs = [as_equation(q) for q in cut(rules(s))]
    if not segs:
        raise Refused('Nothing is typed yet.')
    runs = {t[1] for q in segs for t in tokens(q) if t[0] == 'word'}
    single = {r for r in runs if len(r) == 1}
    known = {r for r in runs if 1 < len(r) < 5 and r.islower() and r[0] != 'd' and r[-1] != 'e' and split_word(r) == list(r) and not set(r) & (single | set('xytzuv'))}
    if '*' not in s and known:                                  # with stars it is written like a program: om*t has a name of two letters
        r = sorted(known)[0]
        raise Refused('Is "%s" one name or a product? For a product put a star between the letters: %s.' % (r, '*'.join(r)))
    T = [pieces(tokens(q), known) for q in segs]
    unknown, var, orders, dot, leib = [], set(), set(), False, False

    def add(u):
        u = u.replace('#', '')
        if u not in unknown:
            unknown.append(u)
    for t in T:
        for i, q in enumerate(t):
            if q[0] == 'leib':
                u, x, k = q[1].split(':')
                add(clean(u))
                var.add(clean(x))
                orders.add(int(k))
            elif q[0] == 'oper':
                var.add(clean(q[1].split(':')[0]))
                w = [z for z in t[i + 1:i + 4] if z[1] not in ('(', '[')]
                if w and w[0][0] == 'name' and not is_func(w[0]) and (len(w) < 2 or w[1][1] in (')', ']')):         # d/dx(y)
                    add(w[0][1])
                    orders.add(int(q[1].split(':')[1]))
            elif q[0] in ('prime', 'dot', 'ord') and i and q[2]:
                p = t[i - 1]
                if p[0] == 'name' and not is_func(p):
                    add(p[1])
                    orders.add(int(q[1]) if q[0] == 'ord' else len(q[1]))
                elif p[0] == 'op' and p[1] in ')]' and i >= 4 and t[i - 2][0] == 'name' and t[i - 3][1] in ('(', '[') and t[i - 4][0] == 'name' and t[i - 4][2] is not None and not is_func(t[i - 4]) \
                        and t[i - 4][1] not in ('x', 't'):
                    add(t[i - 4][1])                                # y(x)'
                    var.add(t[i - 2][1])
                dot = dot or q[0] == 'dot'
            elif q[1] == 'diff' and i >= 5 and t[i - 1][1] == '.' and t[i - 2][1] == ')':           # y(x).diff(x, 2)
                add(t[i - 5][1])
                var.add(t[i - 3][1])
                orders.add(2 if any(z[0] == 'num' for z in t[i:i + 5]) else 1)
            elif q[0] == 'name' and (q[1] in ('diff', 'Diff', 'Derivative') or q[1] == 'D' and i + 1 < len(t) and t[i + 1][1] == '['):
                k = i + 1
                if k + 1 < len(t) and t[k][1] in ('(', '[') and t[k + 1][0] == 'name' and not is_func(t[k + 1]):
                    if t[k + 2][1] in ('(', '[') and t[k + 4][1] in (')', ']') and t[k + 5][1] == ',':
                        add(t[k + 1][1])
                        var.add(t[k + 3][1])
                    elif t[k + 2][1] == ',':
                        add(t[k + 1][1])
                        w = t[k + 4] if t[k + 3][1] in ('(', '{') else t[k + 3]
                        var.add(w[1])
                orders.add(2 if any(z[0] == 'num' and z[1] in '23456' for z in t[i:i + 10]) else 1)
    exact = False
    if not unknown:
        for t in T:                                                 # y^(4) + y = 0
            for i, q in enumerate(t[:-4]):
                if q[0] == 'name' and not is_func(q) and t[i + 1][1] == '^' and t[i + 2][1] == '(' and t[i + 3][0] == 'num' and t[i + 3][1].isdigit() and int(t[i + 3][1]) > 2 and t[i + 4][1] == ')' and q[1] in 'yuwz':
                    add(q[1])
    dls = []
    for t in T:
        dls += [q[1] for q in t if q[0] == 'dl']
    if dls:
        d = sorted(set(dls))
        if unknown:
            raise Refused('Derivatives and differentials (d%s) stand side by side. Please use one kind.' % d[0])
        if len(d) != 2:
            raise Refused('I see only d%s. For an integral begin with int, for an equation both differentials are needed.' % d[0] if len(d) == 1 else 'There are more than two differentials.')
        u = 'y' if 'y' in d else d[1 - d.index('x')] if 'x' in d else d[1 - d.index('t')] if 't' in d else None
        if 't' in d and 'y' not in d:
            u = d[1 - d.index('t')]
        if u is None:
            raise Refused('Is %s a function of %s or the other way round? Please write d%s/d%s.' % (d[0], d[1], d[0], d[1]))
        add(u)
        var.add(d[1 - d.index(u)])
        exact = True
        orders.add(1)
    if not unknown:
        raise Refused("I see neither a derivative nor an integral. Write y' or dy/dx for a derivative, int ... dx for an integral.")
    U = set(unknown)
    # which variable
    heads = []
    for t in T:
        for i in range(len(t) - 3):
            if t[i][0] == 'name' and t[i][1].replace('#', '') in U:
                j = i + 1
                while t[j][0] in ('prime', 'ord', 'dot') and j < len(t) - 3:
                    j += 1
                if t[j][1] in ('(', '[') and t[j + 1][0] == 'name' and t[j + 2][1] in (')', ']') and t[j + 1][1].replace('#', '') not in U and not is_func(t[j + 1]) and t[j + 1][1] not in ('pi', 'Pi', 'e', 'i'):
                    if i or t[j + 1][1] in ('x', 't') or not (j + 3 < len(t) and t[j + 3][1] == '='):
                        heads.append(t[j + 1][1])
    var |= set(heads)
    if len(var) > 1:
        raise Refused('There are several variables (%s). Only one is possible; the others must be constants.' % ', '.join(sorted(var)))
    letters = {q[1].replace('#', '') for t in T for i, q in enumerate(t) if q[0] == 'name' and not is_func(q)} - U
    if not var:
        cand = letters & {'x', 't'}
        if dot and 'x' not in cand:
            cand = {'t'}
        if len(cand) == 2:
            raise Refused('Is %s a function of x or of t? Please write d%s/dx or %s(x).' % (unknown[0], unknown[0], unknown[0]))
        if cand:
            var = cand
        else:
            o = sorted(letters & set(DVARS))
            if o and len(U) == 1 and unknown[0].isupper() and set(o) <= {'r', 's', 'u', 'v', 'z'}:          # P' = r P (1 - P/K): r is a rate
                o = []
                var = {'t'}
            elif o:
                raise Refused('Is %s the variable or a constant? Please write d%s/d%s, or %s(x) for the unknown.' % (o[0], unknown[0], o[0], unknown[0]), ask=('var', unknown[0], o[0]))
            var = {'t'} if 'x' in U or 't' in U or len(U) > 1 or unknown[0] not in ('y', 'u', 'w', 'z', 'f', 'g') else {'x'}
            if var & U:
                raise Refused('Please say what %s depends on, for example d%s/ds.' % (unknown[0], unknown[0]))
    x = var.pop()
    if x in U:
        raise Refused('%s is differentiated and is the variable at the same time.' % x)
    if len(U) == 1 and unknown[0] in 'xy' and {'x': 'y', 'y': 'z'}[unknown[0]] in letters and x == 't' and unknown[0] == 'x':
        raise Refused('There is no equation for y. Is y a constant? Then please take another letter.')
    c = Ctx(U, x, orders, exact)
    for a, b in named.items():
        c.said.append('%s is read as one name. For a product write %s*%s.' % (a, a[0], a[1:]))
        if len(a) == 2 and not re.search(r'(?<![A-Za-z_])%s\s*=' % b, s):          # Tenv or a name that is given a value is no product
            c.other.append(('%s is one name' % a, 'the product %s*%s' % (a[0], a[1:]), a))
    own = {}
    for i, t in enumerate(T):                                   # f(t) = .. or k = 2 beside the equation: put in for the name
        n = definition(t, U, x)
        if n and any(q[0] == 'name' and q[1] == n for j, r in enumerate(T) if j != i for q in r):
            own[i] = n
            c.given.setdefault(n, None)
    for t in T:
        for i, q in enumerate(t[:-3]):
            if q[0] == 'name' and q[1] in STEP and q[1] not in U and t[i + 1][1] in ('(', '[') and t[i + 1][2]:
                z = [w[1] for w in t[i + 2:Expr(t, c).close(i + 1)]]
                if len(z) > 1 and x in z:
                    c.stepped.add(q[1])
    eqs, conds, assume, shown = [], [], {}, []
    for at, (t, raw) in enumerate(zip(T, segs)):
        signs = [i for i, q in enumerate(t) if q[0] == 'op' and q[1] in '<>' and sum((z[1] in ('(', '[', '{')) - (z[1] in (')', ']', '}')) for z in t[:i] if z[0] == 'op') == 0]
        if signs:
            m = re.fullmatch(r'\s*(\S+)\s*([<>])\s*0\s*', raw)
            n0 = pieces(tokens(m.group(1)))[0][1].replace('#', '') if m else None
            if not m or n0 in U:
                raise Refused('I cannot use the condition "%s".%s' % (raw, ' A rule in pieces needs all its pieces, for example: 3 for %s > 2, 0 otherwise.' % x if x in raw else ''))
            if n0 != x:
                assume[safe(n0)] = 'positive' if m.group(2) == '>' else 'negative'
                shown.append('%s %s 0' % (texname(n0), m.group(2)))
            continue
        if t and t[0][0] == 'name' and t[0][1] == 'E' and len(t) > 1 or t and t[0][1] == 'Eq':
            t = t
        if at in own:
            i = next(i for i, q in enumerate(t) if q[1] == '=')
            b = Expr(t[i + 1:], c).all()
            if c.given[own[at]] is not None or set(names_in(b, ('v', 'a'))) & set(c.given) or has(b, ('y', 'D', 'd', 'dl')):
                raise Refused('I cannot use "%s = .." beside the equation. Please put it into the equation yourself.' % own[at])
            c.given[own[at]] = b
            shown.append('%s = %s' % (texname(own[at]) + ('(%s)' % texname(x) if i > 1 else ''), tex(b, x)))
            continue
        r = start_value(t, c)
        if r:
            for (u, k, a), b in r:
                conds.append((u, k, a, b))
                shown.append('%s = %s' % (texname(u) + ("'" * k if k < 4 else '^{(%d)}' % k) + r'\left(%s\right)' % tex(a, x), tex(b, x)))
            continue
        e = [i for i, q in enumerate(t) if q[0] == 'op' and q[1] == '=']
        k = 0
        depth0 = []
        for i, q in enumerate(t):
            if q[0] == 'op':
                k += (q[1] in '([{') - (q[1] in ')]}')
                if q[1] == '=' and k == 0:
                    depth0.append(i)
        if len(e) != 1 or len(depth0) != 1:
            if not e:
                raise Refused('There is no equals sign in "%s".' % raw.replace('\ue007', '').replace('\ue008', '')[:60] if not re.search('[\ue000-\ue006]', raw) else 'There is no equals sign.')
            raise Refused('There is more than one equals sign in one equation.')
        a, b = Expr(t[:e[0]], c).all(), Expr(t[e[0] + 1:], c).all()
        if a == b:
            raise Refused('Both sides of the equation are the same.')
        eqs.append((a, b))
        shown.append(tex(a, x) + ' = ' + tex(b, x))
    if not eqs:
        raise Refused('There are start values but no equation.')
    if own:
        eqs = [(put_in(a, c), put_in(b, c)) for a, b in eqs]
        for n in own.values():
            c.funcs.discard(n)
            c.params.pop(n, None)
    if len(eqs) != len(U):
        if len(U) == 1:
            raise Refused('There are %d equations for one unknown function.' % len(eqs))
        raise Refused('There are %d unknown functions (%s) but %d equation%s.' % (len(U), ', '.join(sorted(U)), len(eqs), '' if len(eqs) == 1 else 's'))
    if any(has(('+', a, b), ('c',)) and ('c', 'oo') in flat((a, b)) for a, b in eqs):
        raise Refused('Infinity cannot stand in an equation.')
    finish_names(c)
    N = {}
    texts = []
    for a, b in eqs:
        if exact:
            a = ('+', a, ('-', b)) if b != ('n', Fraction(0)) else a
            r, d = coefficient(a, None)
            u = unknown[0]
            if r is not None or set(d) != {u, x}:
                raise Refused('Every term must hold d%s or d%s.' % (x, u))
            texts.append('%s + %s*%s = 0' % (text(d[x], x), text(d[u], x), text(('D', u, 1, "'"), x)))
            N[u] = 1
            continue
        if has((a, b), ('dl',)):
            raise Refused('I cannot read the differential here.')
        for u, k in deepest((a, b)):
            N[u] = max(N.get(u, 0), k)
        texts.append('%s = %s' % (strip(text(a, x)), strip(text(b, x))))
    for u in unknown:
        if not N.get(u):
            raise Refused('There is no derivative of %s in the equation.' % u)
    C = []
    for u, k, a, b in conds:
        if {x} & (names_in(a) | names_in(b)) or has((a, b), ('y', 'D')):
            raise Refused('A start value must not contain %s or the unknown.' % x)
        if len(U) == 1 and k >= N[u]:
            raise Refused("The start value for the derivative of order %d is not needed: the equation has order %d." % (k, N[u]))
        C.append('%s(%s) = %s' % (safe(u) if not k else 'D%s(%s)' % ('' if k == 1 else k, safe(u)), strip(text(a, x)), strip(text(b, x))))
    if len(C) > sum(N.values()):
        raise Refused('There are more start values (%d) than an equation of order %d can take.' % (len(C), sum(N.values())))
    if len(eqs) == 1:
        p = {'type': 'ivp' if C else 'ode', 'equation': texts[0], 'function': safe(unknown[0]), 'variable': safe(x), 'order': N[unknown[0]]}
    else:
        p = {'type': 'system', 'equations': texts, 'functions_wanted': [safe(u) for u in unknown], 'variable': safe(x)}
    if C:
        p['conditions'] = C
    if c.funcs:
        p['functions'] = sorted(c.funcs)
    if assume:
        p['assume'] = assume
    return doubtful(Reading(p, shown, notes(c), {safe(a): a for a in c.params}, {'equations': eqs, 'conditions': conds}), c)


def definition(t, U, x):
    """the name when these tokens begin like f(t) = or k ="""
    if len(t) > 2 and t[0][0] == 'name' and not is_func(t[0]) and t[0][1].replace('#', '') not in U and t[0][1] not in (x, 'e', 'i', 'pi', 'E', 'I'):
        if t[1][1] == '=' or len(t) > 5 and t[1][1] == '(' and t[2][1] == x and t[3][1] == ')' and t[4][1] == '=':
            return t[0][1]
    return None


def put_in(e, c):
    if isinstance(e, list):
        return [put_in(a, c) for a in e]
    if not isinstance(e, tuple):
        return e
    if e[0] == 'a' and e[1] in c.given and e[2] != [('v', c.var)]:
        raise Refused('%s is given as a function of %s, so please write it as %s(%s) in the equation.' % (e[1], c.var, e[1], c.var))
    if e[0] in ('a', 'v') and c.given.get(e[1]) is not None:
        return c.given[e[1]]
    return tuple(put_in(a, c) for a in e)


def flat(e):
    o = []
    for a in e:
        if isinstance(a, tuple):
            o.append(a)
            o += flat(a)
        elif isinstance(a, list):
            o += flat(a)
    return o


def deepest(e):
    """(unknown, order) of every derivative, also inside (x y')'"""
    o = []
    for a in e:
        if isinstance(a, tuple) and a and a[0] == 'D':
            o.append((a[1], a[2]))
        elif isinstance(a, tuple) and a and a[0] == 'd':
            o += [(u, k + a[2]) for u, k in deepest((a[1],))]
            o += [(u, a[2]) for u in names_in(a[1], ('y',))]
        elif isinstance(a, (tuple, list)):
            o += deepest(a)
    return o


def strip(s):
    if s.startswith('(') and s.endswith(')'):
        k = 0
        for i, ch in enumerate(s):
            k += (ch == '(') - (ch == ')')
            if k == 0 and i < len(s) - 1:
                return s
        return s[1:-1]
    return s


def start_value(t, c):
    """y(0) = 1, y'(0) = y(0) = 0, dy/dx(0) = 2: [((unknown, order, place), value)] or None"""
    sides, a = [], 0
    for i, q in enumerate(t):
        if q[0] == 'op' and q[1] == '=':
            sides.append(t[a:i])
            a = i + 1
    sides.append(t[a:])
    if len(sides) < 2:
        return None
    o = []
    for side in sides[:-1]:
        if len(side) < 4:
            return None
        k, j = 0, 1
        if side[0][0] == 'leib':
            u, x, n = side[0][1].split(':')
            u, k = clean(u), int(n)
        elif side[0][0] == 'name':
            u = side[0][1].replace('#', '')
            while j < len(side) and side[j][0] in ('prime', 'dot', 'ord'):
                k += int(side[j][1]) if side[j][0] == 'ord' else len(side[j][1])
                j += 1
        else:
            return None
        if u not in c.unknown or j >= len(side) or side[j][1] not in ('(', '['):
            return None
        p = Expr(side, c)
        if p.close(j) != len(side) - 1:
            return None
        inner = side[j + 1:-1]
        if any(q[0] == 'name' and (q[1] in c.unknown or q[1] == c.var) or q[0] in ('prime', 'leib', 'dl') for q in inner) or not inner:
            return None
        o.append((u, k, Expr(inner, c).all()))
    c.value = True
    try:
        v = Expr(sides[-1], c).all()
    finally:
        c.value = False
    return [(q, v) for q in o]
