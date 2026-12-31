# Contributing

**A wrong answer is the most valuable report.** If Plugback says "checked" and the answer is wrong, please open an issue with the form
[Wrong answer](https://github.com/ToukoUrsin/plugback/issues/new?template=wrong-answer.yml). Needed: what you typed, what came back, and why it is wrong
(another program, a value, a book). You need not find the fault.

Also welcome: a text that was understood in the wrong way, an answer marked "not checked" that you can show to be right, a problem that a textbook solves and
Plugback does not.

**Code.** Run the tests first and after (about two minutes):

    pip install -e ".[test]"
    pytest

- For a repaired answer add the problem to `tests/problems.py`. The answer itself is not written down there: the test puts it back into the equation.
- Name the source of a method (paper, book, or program with its licence) at the top of the file. Do not copy or translate code under the GPL or AGPL, or code without a
  clear licence.
- Do not add problem lists from books or other collections.
- An answer that fails its own test must never be shown as an answer. "No answer" is always better than a wrong one.

Contributions are taken under the MIT licence of the project.
