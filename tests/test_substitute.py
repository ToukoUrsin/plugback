"""The small second check must notice wrong answers. Every line here is an answer given by hand, right or wrong."""
import pytest
import substitute as S

EXPLICIT = [
    ('C1*exp(-3*x) + 7/3', 'y1 + 3*y - 7', 1, True), ('C1*exp(-3*x) + 7/2', 'y1 + 3*y - 7', 1, False), ('C1*exp(3*x) + 7/3', 'y1 + 3*y - 7', 1, False),
    ('C1*cos(6*x) + C2*sin(6*x)', 'y2 + 36*y', 2, True), ('C1*cos(6*x) + C2*sin(5*x)', 'y2 + 36*y', 2, False), ('C1*cos(6*x) + C2*sin(6*x) + 1/1000000', 'y2 + 36*y', 2, False),
    ('C1*besselj(3, x) + C2*bessely(3, x)', 'x^2*y2 + x*y1 + (x^2 - 9)*y', 2, True), ('C1*besselj(3, x) + C2*bessely(2, x)', 'x^2*y2 + x*y1 + (x^2 - 9)*y', 2, False),
]


@pytest.mark.parametrize('answer,residual,order,good', EXPLICIT)
def test_explicit(answer, residual, order, good):
    assert (S.ode(['y(x) = ' + answer], 'explicit', residual, order) < S.LIMIT) == good


def test_a_missing_constant_is_noticed():
    with pytest.raises(S.Wrong):
        S.ode(['y(x) = C1*cos(6*x)'], 'explicit', 'y2 + 36*y', 2)


def test_a_wrong_start_value_is_noticed():
    assert S.ode(['y(x) = 5*exp(3*x)'], 'explicit', 'y1 - 3*y', 1, start=[(0, 0, 5)]) < S.LIMIT
    assert S.ode(['y(x) = 4*exp(3*x)'], 'explicit', 'y1 - 3*y', 1, start=[(0, 0, 5)]) > S.LIMIT


def test_implicit_and_parametric():
    assert S.ode(['x^4*y(x) + 2*x + y(x)^3 - C1 = 0'], 'implicit', '4*x^3*y + 2 + (x^4 + 3*y^2)*y1', 1) < S.LIMIT
    assert S.ode(['x^4*y(x) + 2*x + y(x)^2 - C1 = 0'], 'implicit', '4*x^3*y + 2 + (x^4 + 3*y^2)*y1', 1) > S.LIMIT
    assert S.ode(['x = -2*_p/3 + C1/_p^2, y = -_p^2/3 + 2*C1/_p'], 'parametric', 'y - 2*x*y1 - y1^2', 1) < S.LIMIT
    assert S.ode(['x = -2*_p/3 + C1/_p^2, y = -_p^2/3 + C1/_p'], 'parametric', 'y - 2*x*y1 - y1^2', 1) > S.LIMIT
    assert S.ode(['y(x)^2/2 - C1*y(x) - C2 - x = 0'], 'implicit', 'y2 + y1^3', 2) < S.LIMIT
    assert S.ode(['y(x)^3/2 - C1*y(x) - C2 - x = 0'], 'implicit', 'y2 + y1^3', 2) > S.LIMIT


def test_integrals():
    assert S.antiderivative('x*log(x) - x', 'log(x)') < S.LIMIT
    assert S.antiderivative('x*log(x) + x', 'log(x)') > S.LIMIT
    assert S.value('9*pi/4', 'sqrt(9 - x^2)', ['0', '3']) < S.LIMIT
    assert S.value('9*pi/2', 'sqrt(9 - x^2)', ['0', '3']) > S.LIMIT
