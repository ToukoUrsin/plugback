# For AI agents and scripts: one command, one MCP server

Both ask the same function (plugback/steps/ask.py) in a separate solver process. The process is ended when it hangs in a library call, and a new one starts by
itself. Needs Python 3.12 or newer; pip install brings the packages. Nothing is sent anywhere.

    plugback --json "y'' + y = sin(x), y(0) = 1, y'(0) = 0"
    plugback --json "int x*exp(x) dx" --no-steps --seconds 10
    plugback-mcp                                             MCP over standard input and output; tool "solve_math"

**In:** the equation or integral in ordinary notation (switched right sides too: u(t - 2), heaviside(t - 2), f(t) = 0 for t < 2, 3 for t > 2), start values (in the text or apart), seconds (1 to 120).
**Out:** JSON
- **status**: answered | no_finite_value (the integral diverges) | no_solution (nothing fits the given values) | no_answer (nothing found, proves nothing) | not_understood | time_over | solver_error
- **answer** (form, text, tex, number, note; **solutions**: several that all fit the same start values, each with its own valid_when; **solver_note**: what the solver adds without a test; **complex**: true when the solutions are complex; **where_solutions_end**: for general answers), **valid_when** (condition, tex, say: the answer holds only there), **no_finite_value_when** (letters for which the integral diverges, tested), **solution_ends** (from, to: where the solution of a start-value problem ends, measured up to 14 away from the start), **unfinished** (an integral is left)
- **checked** (true or false) and **check** (what was tested), also for no_finite_value and no_solution; **checked_range**: tested only between these places; **test_failed**: a test speaks against the answer. checked = false without it: no test came to a result
- **understood_as** (tex, notes; **only_if** and **other_readings** when a letter such as u(x - 1) was probably, but not surely, the unit step), **spell_it_so** (with not_understood: the texts to choose from), **method**, **steps**, **steps_complete**, **tried**, **message**, **seconds**

Exit code of the command: 0 checked result, 1 result not checked, 2 no answer, 3 not understood, 4 broken or ended.

MCP configuration of a client: {"command": "plugback-mcp"}, or with the full path of the Python that has the package: {"command": "/path/to/python", "args": ["-m", "plugback.agent.mcp"]}
