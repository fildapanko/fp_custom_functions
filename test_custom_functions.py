import numpy as np
import pandas as pd
import pytest
from uncertainties import ufloat as uf

import fp_custom_functions as cf


# ---------- type A / type B ----------

def test_uncertainty_A_known_value():
    # std([1, 2, 3], ddof=1) = 1, n = 3
    assert cf.uncertainty_A([1, 2, 3]) == pytest.approx(1 / np.sqrt(3))


@pytest.mark.parametrize('bad', [[1.0], [], [1, 2, np.nan], [[1, 2], [3, 4]], ['a', 'b']])
def test_uncertainty_A_bad_input(bad):
    with pytest.raises(ValueError):
        cf.uncertainty_A(bad)


def test_uncertainty_B_digital_uniform_and_limit():
    # limit = 10 * 0.5/100 + 3 * 0.01 = 0.08
    assert cf.uncertainty_B_digital(10, 0.5, 3, 0.01, distribution='limit') == pytest.approx(0.08)
    assert cf.uncertainty_B_digital(10, 0.5, 3, 0.01) == pytest.approx(0.08 / np.sqrt(3))


def test_uncertainty_B_digital_array_and_negative_reading():
    out = cf.uncertainty_B_digital(np.array([-10, 10]), 0.5, 3, 0.01, distribution='limit')
    assert out == pytest.approx([0.08, 0.08])


def test_uncertainty_B_digital_bad_distribution():
    with pytest.raises(ValueError):
        cf.uncertainty_B_digital(10, 0.5, 3, 0.01, distribution='normal')


def test_uncertainty_B_reading():
    assert cf.uncertainty_B_reading(1) == pytest.approx(1 / np.sqrt(3))
    assert cf.uncertainty_B_reading(1, fraction=0.5) == pytest.approx(0.5 / np.sqrt(3))


def test_combine():
    assert cf.combine(3, 4) == pytest.approx(5)
    assert isinstance(cf.combine(3, 4), float)
    assert cf.combine(np.array([3, 5]), np.array([4, 12])) == pytest.approx([5, 13])
    with pytest.raises(ValueError):
        cf.combine()


# ---------- Student's coefficient ----------

def test_student_coef_known_values():
    assert cf.student_coef(0.95, 9) == pytest.approx(2.2622, abs=1e-4)
    assert cf.student_coef(0.95, np.inf) == pytest.approx(1.95996, abs=1e-4)


@pytest.mark.parametrize('confidence, dof', [(95, 9), (0, 9), (1, 9), (0.95, 0), (0.95, np.nan), (np.nan, 9)])
def test_student_coef_bad_input(confidence, dof):
    with pytest.raises(ValueError):
        cf.student_coef(confidence, dof)


def test_expand():
    assert cf.expand(0.1, 0.95, 9) == pytest.approx(0.1 * cf.student_coef(0.95, 9))
    assert cf.expand(0.1, 0.95) == pytest.approx(0.1 * 1.95996, abs=1e-4)


# ---------- ufloats from data ----------

def test_ufloat_from_data():
    u = cf.ufloat_from_data([1, 2, 3])
    assert u.n == pytest.approx(2)
    assert u.s == pytest.approx(1 / np.sqrt(3))

    u_b = cf.ufloat_from_data([1, 2, 3], u_B=0.5)
    assert u_b.s == pytest.approx(np.sqrt(1/3 + 0.25))


def test_ufloat_uncertainty_A_and_tuple():
    u = cf.ufloat_uncertainty_A([1, 2, 3])
    assert (u.n, u.s) == pytest.approx((2, 1 / np.sqrt(3)))

    a, b = cf.tuple_ufloat_uncertainty_A([1, 2, 3], [10, 20, 30])
    assert b.n == pytest.approx(20)
    assert b.s == pytest.approx(10 / np.sqrt(3))


# ---------- weighted average ----------

DATA = [uf(1, 1), uf(4, 2)]      # w = 1, 0.25 -> mean 1.6, unc 1/sqrt(1.25), chi2_red 1.8


def test_weight_average_default_is_one_sigma():
    r = cf.weight_average(DATA)
    assert r.n == pytest.approx(1.6)
    assert r.s == pytest.approx(1 / np.sqrt(1.25))


def test_weight_average_accepts_uarray():
    from uncertainties import unumpy as unp
    r = cf.weight_average(unp.uarray([10, 10], [1, 1]))
    assert r.n == pytest.approx(10)
    assert r.s == pytest.approx(1 / np.sqrt(2))


def test_weight_average_confidence_uses_n_minus_1():
    r = cf.weight_average(DATA, confidence=0.9973)
    assert r.s == pytest.approx(1 / np.sqrt(1.25) * cf.student_coef(0.9973, 1))


def test_weight_average_old_behaviour():
    data = [uf(10, 1)] * 10
    r = cf.weight_average(data, confidence=0.9973, dof=9)
    assert r.s == pytest.approx(np.sqrt(1 / 10) * cf.student_coef(0.9973, 9))


def test_weight_average_birge():
    r = cf.weight_average(DATA, birge=True)
    assert r.s == pytest.approx(1 / np.sqrt(1.25) * np.sqrt(1.8))
    # values that agree well are not shrunk
    good = [uf(10, 1), uf(10, 1)]
    assert cf.weight_average(good, birge=True).s == pytest.approx(1 / np.sqrt(2))


def test_birge_ratio():
    assert cf.birge_ratio(DATA) == pytest.approx(1.8)
    with pytest.raises(ValueError):
        cf.birge_ratio([uf(1, 1)])


def test_weight_average_bad_input():
    with pytest.raises(ValueError):
        cf.weight_average([uf(1, 0), uf(2, 1)])
    with pytest.raises(ValueError):
        cf.weight_average(DATA, dof=5)             # dof without confidence
    with pytest.raises(ValueError):
        cf.weight_average([uf(1, 1)], birge=True)


# ---------- dataframe helpers ----------

@pytest.fixture
def df():
    return pd.DataFrame({
        'x': [1, 2, np.nan, 4, 5],
        'y': [10, np.nan, 30, 40, 50],
    })


def test_df_to_arrays_rows_keeps_alignment(df):
    x, y = cf.df_to_arrays(df, ['x', 'y'])
    assert x.tolist() == [1, 4, 5]
    assert y.tolist() == [10, 40, 50]


def test_df_to_arrays_each_and_none(df):
    x, y = cf.df_to_arrays(df, ['x', 'y'], dropna='each')
    assert x.tolist() == [1, 2, 4, 5] and y.tolist() == [10, 30, 40, 50]

    x, y = cf.df_to_arrays(df, ['x', 'y'], dropna=None)
    assert len(x) == len(y) == 5 and np.isnan(x[2])


def test_df_to_arrays_rows_range_and_single_column(df):
    (x,) = cf.df_to_arrays(df, 'x', first_row=3, last_row=5)
    assert x.tolist() == [4, 5]


def test_df_to_arrays_errors(df):
    with pytest.raises(KeyError):
        cf.df_to_arrays(df, ['x', 'z'])
    with pytest.raises(ValueError):
        cf.df_to_arrays(df, 'x', dropna='all')
    text = pd.DataFrame({'a': ['1,5', '2,5']})
    with pytest.raises(ValueError, match='decimal'):
        cf.df_to_arrays(text, 'a')
    dup = pd.DataFrame([[1, 2]], columns=['a', 'a'])
    with pytest.raises(ValueError, match='Duplicate'):
        cf.df_to_arrays(dup, 'a')


def test_df_to_numpy_matrix(df):
    m = cf.df_to_numpy_matrix(df, ['x', 'y'])
    assert m.shape == (5, 2)
    assert cf.df_to_numpy_matrix(df, 'y').shape == (5,)
    with pytest.raises(KeyError):
        cf.df_to_numpy_matrix(df, 'nope')


def test_sheet_url_and_load_sheet(monkeypatch):
    assert cf.sheet_url('ABC', '5') == 'https://docs.google.com/spreadsheets/d/ABC/export?format=csv&gid=5'

    seen = {}
    monkeypatch.setattr(cf.pd, 'read_csv', lambda url, **kw: seen.update(url=url, kw=kw) or 'df')
    assert cf.load_sheet('ABC', decimal=',') == 'df'
    assert seen['url'].endswith('gid=0') and seen['kw'] == {'decimal': ','}


# ---------- fitting ----------

def line(x, a, b):
    return a * x + b


def test_popt_pcov_to_ufloat():
    popt = [1.0, 2.0]
    pcov = [[0.04, 0.01], [0.01, 0.09]]
    a, b = cf.popt_pcov_to_ufloat(popt, pcov)
    assert (a.s, b.s) == pytest.approx((0.2, 0.3))
    a, b = cf.popt_pcov_to_ufloat(popt, pcov, correlated=True)
    assert (a.s, b.s) == pytest.approx((0.2, 0.3))
    assert (a + b).s != pytest.approx(np.hypot(0.2, 0.3))     # correlation is carried


def test_popt_pcov_to_ufloat_bad_pcov():
    with pytest.raises(ValueError):
        cf.popt_pcov_to_ufloat([1, 2], np.full((2, 2), np.inf))
    with pytest.raises(ValueError):
        cf.popt_pcov_to_ufloat([1, 2], [[1.0]])


def test_fit_line():
    rng = np.random.default_rng(0)
    x = np.arange(10, dtype=float)
    y = 2 * x + 1 + rng.normal(0, 0.1, x.size)
    res = cf.fit(line, x, y)
    a, b = res.params
    assert a.n == pytest.approx(2, abs=5 * a.s)
    assert b.n == pytest.approx(1, abs=5 * b.s)
    assert res.dof == 8
    assert res.chi2_red == pytest.approx(res.chi2 / 8)


def test_fit_with_sigma_is_absolute_by_default():
    rng = np.random.default_rng(1)
    x = np.arange(10, dtype=float)
    sigma = np.full(10, 0.1)
    y = 2 * x + 1 + rng.normal(0, 0.1, 10)
    res = cf.fit(line, x, y, sigma=sigma)
    # for a linear fit with 10 equal sigma the pcov must not depend on the scatter of y
    res_abs = cf.fit(line, x, y + 0.05, sigma=sigma)
    assert res.pcov == pytest.approx(res_abs.pcov)
    assert 0 < res.chi2_red < 5


def test_fit_errors():
    with pytest.raises(ValueError):
        cf.fit(line, [1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        cf.fit(line, [1, 2, 3], [1, 2, 3], sigma=[1, 1])


@pytest.mark.filterwarnings('ignore')
def test_fit_unestimable_covariance():
    x = np.arange(10, dtype=float)
    with pytest.raises(RuntimeError):
        cf.fit(lambda x, a, b: a * x, x, 2 * x)      # b does nothing -> pcov is inf


# ---------- LaTeX ----------

def test_ufloat_to_latex_documented_format():
    u = uf(1.2345, 0.0432)
    assert cf.ufloat_to_latex(u) == [r'$1.23 \pm 0.04$']
    assert cf.ufloat_to_latex(u, digit=2) == [r'$1.234 \pm 0.043$']
    assert cf.ufloat_to_latex(u, fmt='uS') == ['$1.23(4)$']


def test_ufloat_to_latex_several_and_arrays():
    u, v = uf(1.2345, 0.0432), uf(10.0, 0.5)
    assert len(cf.ufloat_to_latex(u, v)) == 2
    assert len(cf.ufloat_to_latex([u, v], np.array([u, v]))) == 4


def test_ufloat_to_latex_rejects_floats():
    with pytest.raises(TypeError):
        cf.ufloat_to_latex(1.5)


# ---------- old names ----------

def test_StudCoef_deprecated_but_works():
    with pytest.warns(DeprecationWarning):
        assert cf.StudCoef(0.95, 9) == pytest.approx(cf.student_coef(0.95, 9))


def test_uarray_to_latex_deprecated_old_behaviour(capsys):
    u = uf(1.2345, 0.0432)
    with pytest.warns(DeprecationWarning):
        assert cf.uarray_to_latex(u, only_return=True) == [r'$1.23 \pm 0.04$']
    with pytest.warns(DeprecationWarning):
        assert cf.uarray_to_latex(u) is None
    assert capsys.readouterr().out.strip() == r'$1.23 \pm 0.04$'
    with pytest.warns(DeprecationWarning):
        assert cf.uarray_to_latex(u, format='uS', only_return=True) == ['$1.23(4)$']


def test_all_names_exist():
    missing = [n for n in cf.__all__ if not hasattr(cf, n)]
    assert not missing
