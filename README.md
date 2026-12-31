# Plugback

Plugback solves differential equations and integrals and shows the steps. It then checks each answer by putting it back into the equation, and tells you what it
checked and what it could not check.

It is free, it runs on your own computer, and nothing you type is sent anywhere.

**Try it in the browser: https://toukoursin.github.io/plugback/** (the first visit fetches about 24 MB; after that it starts in a few seconds)

## Three examples

An equation with start values:

    $ plugback "y'' + y = sin(x), y(0) = 1, y'(0) = 0"
    Read as: y is the unknown, a function of x.

      y(x) = -x*cos(x)/2 + sin(x)/2 + cos(x)

    Checked: The answer was compared with a numerical solution, step by step from the start to both sides, up to
    14 away or to where the solution ends: it follows it all the way.

More than one solution fits, and it says so:

    $ plugback "y' = 3 y^(2/3), y(0) = 0"
    Read as: y is the unknown, a function of x.

      y(x) = 0
      y(x) = piecewise(0, x < 0, x^3)

    These start values do not fix one solution. The two given here were tested. There are infinitely many more.
    They stay at 0 and leave it later (tested: this one, moved by 1).
    Checked: Each of the 2 solutions was tested by itself. The answer was compared with a numerical solution, step
    by step from the start to both sides, up to 14 away or to where the solution ends: it follows it all the way.

An integral with a letter in it. The answer comes with the condition under which it holds:

    $ plugback "int_0^1 x^a dx"
    Read as: The variable is x. a is a constant.

      1/(a + 1)

    Holds for a > -1. For other values of the letters it was not confirmed.
    No finite value for a <= -1.
    Checked: The value was compared with a numerical integration that knows nothing of the way it was found: equal
    to at least 8 digits. Tested with 5 values of a between -0.634 and 2.79 that fit the condition, positive and
    negative ones.

Plugback says when the integral has no finite value, when nothing fits the given start values, and when it found nothing. "No answer" does not mean that there is none.

## Install

Python 3.12 or newer:

    pip install git+https://github.com/ToukoUrsin/plugback

This brings SymPy, mpmath, python-flint and NumPy. Then:

    plugback "int x^2 ln(x) dx"              the answer and the check
    plugback "int x^2 ln(x) dx" --steps      with the steps (formulas in TeX)
    plugback --json "y' = 2x y"              everything as JSON, for programs

In Python:

    import plugback
    r = plugback.ask("y'' + y = sin(x), y(0) = 1, y'(0) = 0")
    r["answer"]["text"], r["checked"], r["check"]

`plugback.solve({...})` takes a differential equation in the exact form of [docs/SPEC.md](docs/SPEC.md) and gives only its solutions.

For AI agents there is an MCP server with one tool, `solve_math`:

    {"mcpServers": {"plugback": {"command": "plugback-mcp"}}}

All fields of the answer: [docs/AGENTS.md](docs/AGENTS.md). How to type an equation: as in a textbook. `y'` or `dy/dx`, `int ... dx`, `int_0^1 ... dx`, start values after a comma,
`u(t - 2)` for a step at 2. When a text can be read in two ways (`1/2x`), Plugback asks for brackets and does not guess.

## How the check works

- **Differential equations.** The answer is put into the equation at random points, its constants fitted to random starting values.
- **With start values.** The equation is solved a second time by numbers alone, step by step, and the answer must follow that solution, over jumps too.
- **Integrals.** The derivative of the answer is compared with the integrand. With limits, the value is compared with a numerical integration.
- **Steps.** Every line is tested before it is shown. When one line fails, no steps are shown.

An answer that fails is thrown away or shown with a clear warning.

**What "checked" does not mean**

- It is not a proof. The tests are numbers at a finite number of points.
- With start values the test goes at most 14 away from the start. If it could only test a part, it says which part.
- With letters (like `a` in `x^a`) only some values of the letters are tested.
- It does not say that the list of solutions is complete. Special solutions beside the general one can be missing: for `y'^2 = 4y` the solution `y = 0` is not named.
- It checks the question as Plugback read it. Look at the line "Read as".

## What it cannot do

- impulses, `delta(t - a)` (steps `u(t - a)` work)
- partial differential equations, equations with delays, integral equations
- many integrals with roots beyond the simple ones, for example `int sqrt(x^3 + x + 1) dx`
- integrals over areas or along curves, infinite sums, limits
- equations that have no solution in known functions: it gives no numerical solution instead
- answers are not always in their shortest form, and some hold functions such as `hyp2f1` or `besselj`
- hard problems can use up the time limit (30 seconds unless you say otherwise)

## Results

Measured on 31 December 2026 with the solver as it stood on 26 December, without the optional program FriCAS. Every program had 60 seconds and 4 GB for each problem, on
the same machines. Two independent checking programs judged each answer, and a third one the answers with start values. The agents that wrote the solver never saw these problems.
The textbook statements come from books, so we do not publish them.

| Problems kept aside | Plugback | Mathilda 0.7402 | SymPy 1.14.0 |
|---|---|---|---|
| Textbook differential equations (1,189) | **1,030 = 86.6 %** | 874 = 73.5 % | 419 = 35.2 % |
| Textbook and contest integrals (737) | **654 = 88.7 %** | 645 = 87.5 % | 408 = 55.4 % |
| Generated differential equations (1,203) | **1,173 = 97.5 %** | 805 = 66.9 % | 366 = 30.4 % |
| Generated integrals (821) | 672 = 81.9 % | **755 = 92.0 %** | 500 = 60.9 % |
| Answers judged wrong, all four sets | **0** | 10, and 7 on a wrong branch (right only in places) | 44, and 18 on a wrong branch |

A separate test agent also made 1,000 equations of an ordinary first course (26 December 2026). Plugback: 99.9 % right, none wrong. SymPy: 83.7 % right, 1.4 % wrong.

The same agent then typed 1,000 more problems the way a student types them (700 equations, 300 integrals; 31 December 2026, a few small commits before this release).
Plugback: 996 right, none wrong, 3 not understood, 1 without an answer. In 400 short texts made to confuse its reader, none was answered wrongly: 370 right, 27 rightly asked back,
3 not understood.

**What these numbers do not prove**

- The textbook problems are classics. The AI models that wrote the code may have met some of them before.
- The generated problems come from our own generators.
- "0 wrong" is what our checking programs saw in these sets. It is not a promise.
- No commercial program was measured. Other free programs (FriCAS, Maxima, Giac, Reduce) were not run on these sets.
- The lead of 1.2 points on textbook integrals is too small to mean anything.

## A wrong answer?

Please tell us: [open an issue](https://github.com/ToukoUrsin/plugback/issues/new?template=wrong-answer.yml) with what you typed and what came back. A wrong answer that is marked "checked" is
the most useful report there is. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Who made it

Written by AI agents (Claude) under Touko Ursin's direction. The mathematics comes from published books and papers; the files that hold a method name them.

The web page is in `page/`, with its own [README](page/README.md). Tests: `pip install -e ".[test]"`, then `pytest`.

## Licence

[MIT](LICENSE). [NOTICE](NOTICE) holds the notice of Rubi, whose rules parts of the integrator follow. [THIRD_PARTY.md](THIRD_PARTY.md) lists everything else that is used.
