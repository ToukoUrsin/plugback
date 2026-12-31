"""Every problem of problems.py is solved and the answer is put back by substitute.py, which shares no code with the package."""
import problems
import pytest
import substitute

import plugback

SECONDS = 45


def ask(text):
    r = plugback.ask(text, seconds=SECONDS, steps=False)
    assert r['status'] == 'answered', r
    assert not r.get('unfinished'), r
    assert not r.get('test_failed'), r
    return r


def right(error, r):
    assert error < substitute.LIMIT, 'error %.1e in %s' % (error, r['answer']['text'])


@pytest.mark.parametrize('typed,order,residual,options', [pytest.param(*p, id=p[0]) for ps in problems.ODES.values() for p in ps])
def test_equation(typed, order, residual, options):
    r = ask(typed)
    right(substitute.ode(r['answer']['text'], r['answer']['form'], residual, order, **options), r)


@pytest.mark.parametrize('typed,names,residuals,options', [pytest.param(*p, id=p[0]) for p in problems.SYSTEMS])
def test_system(typed, names, residuals, options):
    r = ask(typed)
    right(substitute.system(r['answer']['text'], residuals, names.split(), **options), r)


@pytest.mark.parametrize('typed,integrand,options', [pytest.param(*p, id=p[0]) for p in problems.INTEGRALS])
def test_integral(typed, integrand, options):
    r = ask(typed)
    right(substitute.antiderivative(r['answer']['text'][0], integrand, **options), r)


@pytest.mark.parametrize('typed,integrand,cuts,options', [pytest.param(*p, id=p[0]) for p in problems.VALUES])
def test_integral_with_limits(typed, integrand, cuts, options):
    r = ask(typed)
    right(substitute.value(r['answer']['text'][0], integrand, cuts, **options), r)


@pytest.mark.parametrize('typed,status', problems.NO_VALUE)
def test_no_value(typed, status):
    r = plugback.ask(typed, seconds=SECONDS, steps=False)
    assert r['status'] == status and r['checked'] and 'answer' not in r, r


@pytest.mark.parametrize('typed', problems.REFUSED)
def test_refused(typed):
    r = plugback.ask(typed, seconds=SECONDS)
    assert r['status'] == 'not_understood' and r['message'], r
