# library imports
import warnings                                 # deprecation warnings for the old function names
from typing import NamedTuple                   # result of fit()
import pandas as pd                             # tables, dataframes
import numpy as np                              # arrays, numerical computations
import matplotlib.pyplot as plt                 # plots
from uncertainties import ufloat as uf          # uncertainty propagation
from uncertainties import unumpy as unp         # numpy + ufloat
from uncertainties import correlated_values     # popt, pcov, correlations
from uncertainties import umath                 # math functions for ufloat
from scipy.optimize import curve_fit            # fitting
from scipy import stats                         # Student's coefficient, ...

__version__ = '0.1.0'

# what "from custom_functions import *" brings in
# the first group are the library aliases (kept so the old notebooks keep working),
# delete that group if you prefer to import the libraries yourself
__all__ = [
    # library aliases
    'pd', 'np', 'plt', 'uf', 'unp', 'umath', 'correlated_values', 'curve_fit', 'stats',
    # uncertainties
    'uncertainty_A', 'uncertainty_B_digital', 'uncertainty_B_reading', 'combine', 'expand', 'student_coef',
    'ufloat_from_data', 'ufloat_uncertainty_A', 'tuple_ufloat_uncertainty_A',
    'weight_average', 'birge_ratio',
    # data loading
    'sheet_url', 'load_sheet', 'df_to_numpy_matrix', 'df_to_arrays',
    # fitting
    'popt_pcov_to_ufloat', 'fit', 'FitResult',
    # output
    'ufloat_to_latex',
    # old names (deprecated)
    'StudCoef', 'uarray_to_latex',
]


# ----------------------------------------------------------------------------
# internal helpers
# ----------------------------------------------------------------------------

# warning for the old names
def _deprecated(old, new):
    warnings.warn(f'{old} is deprecated, use {new} instead', DeprecationWarning, stacklevel=3)


# measurements -> checked 1D float array
def _as_1d_float(data, name='data'):
    arr = np.asarray(data, dtype=float)             # raises ValueError for text values
    if arr.ndim != 1:
        raise ValueError(f'{name} must be 1D, got shape {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name} contains NaN or inf')

    return arr


# column name(s) -> checked list of column names
def _check_columns(df, column):
    column = [column] if isinstance(column, str) else list(column)

    missing = [s for s in column if s not in df.columns]
    if missing:
        raise KeyError(f'Missing columns: {missing}')

    duplicated = [s for s in column if (df.columns == s).sum() > 1]
    if duplicated:
        raise ValueError(f'Duplicate column names in the dataframe: {duplicated}')

    return column


# dataframe/series -> numpy with a readable error message
def _to_numpy(obj, dtype):
    try:
        return obj.to_numpy(dtype=dtype)
    except (ValueError, TypeError) as err:
        raise ValueError(
            f'Could not convert the data to {getattr(dtype, "__name__", dtype)}; '
            f'check for text values or decimal commas (use decimal="," in read_csv)'
        ) from err


# weighted mean, its standard uncertainty and the reduced chi^2
def _weighted_mean(data):
    values = np.asarray(unp.nominal_values(data), dtype=float)
    errors = np.asarray(unp.std_devs(data), dtype=float)

    if values.ndim != 1 or values.size < 1:
        raise ValueError('data must be a non-empty 1D array of ufloats')
    if not np.isfinite(values).all():
        raise ValueError('data contains NaN or inf values')
    if not (np.isfinite(errors).all() and (errors > 0).all()):
        raise ValueError('all uncertainties must be finite and larger than 0')

    weights = 1 / errors**2
    mean = np.sum(weights * values) / np.sum(weights)
    unc = np.sqrt(1 / np.sum(weights))

    dof = values.size - 1
    chi2_red = np.sum(((values - mean) / errors)**2) / dof if dof > 0 else np.nan

    return mean, unc, chi2_red


# ----------------------------------------------------------------------------
# uncertainties -- everything returns the standard uncertainty (1 sigma)
# ----------------------------------------------------------------------------

# type A uncertainty
def uncertainty_A(data):
    """
    Type A uncertainty (standard error of the mean).

    Parameters
    ----------
    data : list or numpy array
        Measurements (1D, at least 2 values, no NaN).

    Returns
    -------
    float
        Type A uncertainty (1 sigma).
    """
    arr = _as_1d_float(data)
    n = arr.size
    if n < 2:
        raise ValueError('Type A uncertainty needs at least 2 measurements')

    s = np.std(arr, ddof=1)
    u_A = s / np.sqrt(n)

    return float(u_A)


# type B uncertainty for digital instruments
# everything must be in the correct units; works for a single set of conditions only
def uncertainty_B_digital(reading, percent_reading, digits, resolution, distribution='uniform'):
    """
    Type B uncertainty for digital measurements.

    The limiting (maximum) error is reading * percent_reading/100 + digits * resolution.
    By default it is divided by sqrt(3) (uniform distribution), so the result
    is a standard uncertainty like the other functions here.

    Parameters
    ----------
    reading : float or array
        Measured value.
    percent_reading : float
        % of reading.
    digits : float
        Number of digits.
    resolution : float
        Smallest division (least significant digit).
    distribution : str
        'uniform' -> standard uncertainty = limiting error / sqrt(3) (default)
        'limit'   -> the limiting (maximum) error is kept as it is

    Returns
    -------
    float or array
        Type B uncertainty.
    """
    # max_error -- limiting (maximum) error
    max_error = np.abs(reading) * (percent_reading/100) + digits * resolution

    if distribution == 'uniform':
        u_B = max_error / np.sqrt(3)
    elif distribution == 'limit':
        u_B = max_error
    else:
        raise ValueError("distribution must be 'uniform' or 'limit'")

    return u_B


# type B uncertainty from reading the smallest division
def uncertainty_B_reading(division, fraction=1.0):
    """
    Type B uncertainty for reading from a scale, e.g. a ruler.

    Uniform distribution with half-width = fraction * smallest division,
    so the standard uncertainty is fraction * division / sqrt(3).
    The default (fraction = 1) takes the whole smallest division as the
    half-width; use fraction = 0.5 if you estimate the reading to half a division.

    Parameters
    ----------
    division : float
        Smallest division.
    fraction : float
        Part of the smallest division used as the half-width (default 1).

    Returns
    -------
    float
        Type B uncertainty.
    """
    u_B = division * fraction / np.sqrt(3)

    return u_B


# combining independent uncertainties
def combine(*u):
    """
    Quadrature sum of independent standard uncertainties, sqrt(u1^2 + u2^2 + ...).

    Parameters
    ----------
    *u : float or array
        Two or more standard uncertainties in the same units (e.g. type A and type B).

    Returns
    -------
    float or array
        Combined standard uncertainty.
    """
    if not u:
        raise ValueError('combine needs at least one uncertainty')

    total = np.sqrt(sum(np.square(np.asarray(v, dtype=float)) for v in u))

    return float(total) if np.ndim(total) == 0 else total


# Student's coefficient
def students_coef(confidence, dof):
    """
    Student's coefficient for the given confidence level and degrees of freedom.

    Parameters
    ----------
    confidence : float
        Confidence level between 0 and 1, typical values 0.683, 0.9973
        (not in percent!).
    dof : int or float
        Degrees of freedom, for simple statistics (array.size - 1).
        Use np.inf for the normal distribution.

    Returns
    -------
    float
        Student's coefficient.
    """
    if not 0 < confidence < 1:
        raise ValueError(f'confidence must be between 0 and 1 (not in percent), got {confidence}')
    if not dof >= 1:
        raise ValueError(f'dof must be at least 1, got {dof}')

    alpha = 1 - confidence

    return float(stats.t.ppf(1 - alpha/2, dof))


# expanded uncertainty
def expand(u, confidence=0.9973, dof=np.inf):
    """
    Converts a standard uncertainty to an expanded one (u * Student's coefficient).

    Do this only at the very end, after all uncertainties are combined.

    Parameters
    ----------
    u : float or array
        Standard uncertainty (1 sigma).
    confidence : float
        Confidence level between 0 and 1 (default 0.9973).
    dof : int or float
        Degrees of freedom (default np.inf -> normal distribution).

    Returns
    -------
    float or array
        Expanded uncertainty.
    """
    return u * students_coef(confidence, dof)


# weighted average
def weight_average(data, confidence=None, dof=None, birge=False):
    """
    Weighted average with weights 1/sigma^2.

    By default the result has the standard uncertainty (1 sigma) of the weighted
    average. The inputs are assumed to be independent.

    Parameters
    ----------
    data : uarray or list of ufloats
        Results and their uncertainties (all uncertainties must be larger than 0).
    confidence : float or None
        If given, the uncertainty is multiplied by the Student's coefficient for
        this confidence level (e.g. 0.9973). Default None -> no expansion.
    dof : int or None
        Degrees of freedom for the Student's coefficient.
        Default None -> len(data) - 1. Only used together with confidence.
    birge : bool
        True -> if the values scatter more than their uncertainties allow
        (reduced chi^2 > 1), the uncertainty is multiplied by sqrt(reduced chi^2)
        (Birge ratio). Needs at least 2 values.

    Returns
    -------
    ufloat
        Weighted average.
    """
    mean, unc, chi2_red = _weighted_mean(data)
    n = np.size(data)

    if birge:
        if n < 2:
            raise ValueError('birge=True needs at least 2 values')
        unc = unc * max(1.0, np.sqrt(chi2_red))

    if confidence is not None:
        if dof is None:
            dof = n - 1
        unc = unc * students_coef(confidence, dof)
    elif dof is not None:
        raise ValueError('dof is only used together with confidence')

    return uf(mean, unc)


# consistency of the values in a weighted average
def birge_ratio(data):
    """
    Reduced chi^2 of the values around their weighted average.

    Around 1 -> the values agree within their uncertainties.
    Much larger than 1 -> they scatter more than the uncertainties say.

    Parameters
    ----------
    data : uarray or list of ufloats
        Results and their uncertainties (at least 2 values).

    Returns
    -------
    float
        Reduced chi^2 (chi^2 / (n - 1)).
    """
    if np.size(data) < 2:
        raise ValueError('birge_ratio needs at least 2 values')

    return float(_weighted_mean(data)[2])


# ufloat from the arithmetic mean (+ optional type B)
def ufloat_from_data(data, u_B=0.0):
    """
    Converts a dataset to a ufloat: arithmetic mean +- (type A and type B combined).

    Parameters
    ----------
    data : list or numpy array
        Dataset of measurements.
    u_B : float
        Type B standard uncertainty in the same units (default 0 -> only type A).

    Returns
    -------
    ufloat
    """
    arr = _as_1d_float(data)

    return uf(np.mean(arr), combine(uncertainty_A(arr), u_B))


# ufloat from the arithmetic mean
def ufloat_uncertainty_A(data):
    """
    Converts a dataset to a ufloat (arithmetic mean +- type A uncertainty).

    Parameters
    ----------
    data : list or numpy array
        Dataset of measurements.

    Returns
    -------
    ufloat
    """
    return ufloat_from_data(data)


# ufloat for several datasets
def tuple_ufloat_uncertainty_A(*data):
    """
    Converts each input dataset to a ufloat (arithmetic mean +- type A uncertainty).

    Parameters
    ----------
    *data : list or numpy array
        One or more datasets of measurements.

    Returns
    -------
    tuple(ufloat, ...)
        One ufloat per dataset.
    """
    return tuple(ufloat_from_data(v) for v in data)


# ----------------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------------

# link for loading Google Sheets
def google_sheet_url(sheet_id, gid='0'):
    """
    CSV export link of a Google Sheet (it has to be shared by link).

    Parameters
    ----------
    sheet_id : str
        Spreadsheet ID (the long part of the sheet's address).
    gid : str
        Tab ID (the number after gid= in the address).

    Returns
    -------
    str
        Export link.
    """
    return f'https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}'


# loading Google Sheets
def load_google_sheet(sheet_id, gid='0', **read_csv_kwargs):
    """
    Loads a Google Sheet as a dataframe, e.g. df = load_sheet('SPREADSHEET_ID', '0', decimal=',').

    Parameters
    ----------
    sheet_id : str
        Spreadsheet ID.
    gid : str
        Tab ID (default '0').
    **read_csv_kwargs
        Passed to pd.read_csv (e.g. decimal=',' if the sheet uses decimal commas).

    Returns
    -------
    dataframe
    """
    return pd.read_csv(google_sheet_url(sheet_id, gid), **read_csv_kwargs)


# loading from df into numpy, needs .T for the correct allocation
def df_to_numpy_matrix(df, column, dtype=float):
    """
    Converts the selected columns of a dataframe to a numpy array.

    NaN values are kept. Use .T to get one row per column.

    Parameters
    ----------
    df : dataframe
        Dataframe to be converted to a numpy object.
    column : str or list[str]
        Column name (str) or list of column names (list[str]).
    dtype : type
        Data type of the resulting array (default float).

    Returns
    -------
    numpy.ndarray
        Matrix of the selected columns; 1D array if a single column is given.
    """
    column = _check_columns(df, column)

    data = _to_numpy(df[column], dtype)

    return data[:, 0] if len(column) == 1 else data


# loading from df into individual arrays
def df_to_arrays(df, column, first_row=0, last_row=None, dtype=float, dropna='rows'):
    """
    Extracts the selected columns of a dataframe as separate numpy arrays.

    Parameters
    ----------
    df : dataframe
        Source dataframe.
    column : str or list[str]
        Column name (str) or list of column names (list[str]).
    first_row : int
        First row (index) to include.
    last_row : int or None
        Row (index) at which to stop (exclusive); None = until the end.
    dtype : type
        Data type of the resulting arrays (default float).
    dropna : str or None
        'rows' -> a row with NaN in any selected column is dropped from all
                  arrays, so the arrays stay aligned (default)
        'each' -> NaN values are dropped from each column separately
                  (the arrays can have different lengths and no longer match row by row)
        None   -> NaN values are kept

    Returns
    -------
    list[numpy.ndarray]
        One array per column.
    """
    if dropna not in ('rows', 'each', None):
        raise ValueError("dropna must be 'rows', 'each' or None")

    column = _check_columns(df, column)
    sub = df[column].iloc[first_row:last_row]

    if dropna == 'rows':
        sub = sub.dropna()

    if dropna == 'each':
        return [_to_numpy(sub[s].dropna(), dtype) for s in column]

    return [_to_numpy(sub[s], dtype) for s in column]


# ----------------------------------------------------------------------------
# fitting
# ----------------------------------------------------------------------------

# conversion from popt and pcov to ufloats
def popt_pcov_to_ufloat(popt, pcov, correlated=False):
    """
    Converts the result of curve_fit (popt, pcov) to ufloats.

    Parameters
    ----------
    popt : array_like
        Optimal parameters from curve_fit.
    pcov : array_like
        Covariance matrix from curve_fit.
    correlated : bool
        True  -> ufloats carry correlations between parameters
        False -> independent ufloats (only sqrt of the pcov diagonal)

    Returns
    -------
    tuple(ufloat, ...)
        Parameters with uncertainties.
    """
    popt = np.asarray(popt, dtype=float)
    pcov = np.asarray(pcov, dtype=float)

    if pcov.shape != (popt.size, popt.size):
        raise ValueError(f'pcov must have shape ({popt.size}, {popt.size}), got {pcov.shape}')
    if not np.isfinite(pcov).all():
        raise ValueError('pcov contains inf or NaN, the covariance could not be estimated')

    if correlated:
        return tuple(correlated_values(popt, pcov))

    perr = np.sqrt(np.diag(pcov))

    return tuple(uf(v, e) for v, e in zip(popt, perr))


# result of fit()
class FitResult(NamedTuple):
    """
    Result of fit().

    params : tuple(ufloat, ...)
        Fitted parameters with uncertainties.
    chi2 : float
        Sum of squared residuals divided by sigma. Without sigma it is only the
        plain sum of squared residuals (not a real chi^2).
    dof : int
        Degrees of freedom (number of points - number of parameters).
    chi2_red : float
        chi2 / dof (NaN if dof is 0).
    popt : numpy.ndarray
        Optimal parameters (nominal values).
    pcov : numpy.ndarray
        Covariance matrix from curve_fit.
    """
    params: tuple
    chi2: float
    dof: int
    chi2_red: float
    popt: np.ndarray
    pcov: np.ndarray


# fit with curve_fit, ufloats and chi^2 in one step
def fit(f, x, y, p0=None, sigma=None, absolute_sigma=None, correlated=True, **kwargs):
    """
    Fits y = f(x, *params) with curve_fit and returns the parameters as ufloats.

    Parameters
    ----------
    f : function
        Model, f(x, *params).
    x : array_like
        Independent variable.
    y : array_like
        Measured values.
    p0 : array_like or None
        Initial guess of the parameters.
    sigma : array_like or None
        Uncertainties of y (1 sigma).
    absolute_sigma : bool or None
        Passed to curve_fit. Default None -> True if sigma is given, otherwise False.
        True means sigma is taken as real uncertainties, False means only the
        relative sizes of sigma matter and pcov is rescaled to the scatter of the data.
    correlated : bool
        True -> the ufloats carry correlations between parameters (default).
    **kwargs
        Passed to curve_fit (bounds, maxfev, method, ...).

    Returns
    -------
    FitResult
        Named tuple (params, chi2, dof, chi2_red, popt, pcov).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim == 1 and x.size != y.size:
        raise ValueError(f'x and y have different lengths ({x.size} and {y.size})')

    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.shape != y.shape:
            raise ValueError('sigma must have the same shape as y')

    if absolute_sigma is None:
        absolute_sigma = sigma is not None

    popt, pcov = curve_fit(f, x, y, p0=p0, sigma=sigma,
                           absolute_sigma=absolute_sigma, **kwargs)

    if not np.isfinite(pcov).all():
        raise RuntimeError('Covariance could not be estimated (check the model and p0)')

    residuals = y - f(x, *popt)
    if sigma is not None:
        residuals = residuals / sigma

    chi2 = float(np.sum(residuals**2))
    dof = int(y.size - popt.size)
    chi2_red = chi2 / dof if dof > 0 else float('nan')

    params = popt_pcov_to_ufloat(popt, pcov, correlated=correlated)

    return FitResult(params, chi2, dof, chi2_red, popt, pcov)


# ----------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------

# ufloats to LaTeX
def ufloat_to_latex(*array, digit=1, fmt='u', style='L', mark='$'):
    """
    Formats ufloats as LaTeX strings (e.g. $1.23 \\pm 0.04$).

    Parameters
    ----------
    *array : ufloat
        One or more ufloats to format (lists/arrays of ufloats are also accepted).
    digit : int
        Number of significant digits of the uncertainty
        (digit=1 gives 1.23 +- 0.04, digit=2 gives 1.234 +- 0.043).
    fmt : str
        ufloat format type: 'u' -> value \\pm uncertainty,
        'uS' -> shorthand with the uncertainty in parentheses, e.g. 1.23(4).
    style : str
        Output style; 'L' for LaTeX.
    mark : str or tuple(str, str) or None
        Text put around each result (default '$').
        '$$'        -> display math, $$1.23 \\pm 0.04$$
        '' or None  -> no marks, 1.23 \\pm 0.04 (e.g. inside your own $...$)
        A single string is used on both sides. Use a tuple (opening, closing)
        when they differ, e.g. mark=(r'\\(', r'\\)').

    Returns
    -------
    list[str]
        One formatted string per ufloat (print them yourself if you need to).
    """
    if mark is None:
        mark = ''
    if isinstance(mark, str):
        start = end = mark
    elif isinstance(mark, (tuple, list)) and len(mark) == 2 and all(isinstance(m, str) for m in mark):
        start, end = mark
    else:
        raise TypeError('mark must be a string or a tuple of two strings (opening, closing)')

    items = []
    for a in array:
        if isinstance(a, (list, tuple, np.ndarray)):
            items.extend(np.ravel(a))
        else:
            items.append(a)

    for u in items:
        if not hasattr(u, 'std_dev'):
            raise TypeError(f'Expected a ufloat, got {type(u).__name__}')

    return [f'{start}{u:.{digit}{fmt}{style}}{end}' for u in items]


# same as ufloat_to_latex, just prints it
def ufloat_print_latex(*array, digit=1, fmt='u', style='L', mark='$'):
    """
    Prints the ufloat as LaTeX styled code.
    """
    
    items = []
    for a in array:
        if isinstance(a, (list, tuple, np.ndarray)):
            items.extend(np.ravel(a))
        else:
            items.append(a)

    for u in items:
        if not hasattr(u, 'std_dev'):
            raise TypeError(f'Expected a ufloat, got {type(u).__name__}')

    output = [f'{mark}{u:.{digit}{fmt}{style}}{mark}' for u in items]
    for s in output:
        print(s)


# ----------------------------------------------------------------------------
# old names (deprecated, kept so the old notebooks keep working)
# ----------------------------------------------------------------------------

# old name of student_coef
def StudCoef(confidence, dof):
    """Deprecated, use student_coef."""
    _deprecated('StudCoef', 'student_coef')

    return students_coef(confidence, dof)


# old name of ufloat_to_latex (prints unless only_return=True)
def uarray_to_latex(*array, digit=1, format='u', style='L', only_return=False):
    """Deprecated, use ufloat_to_latex (it always returns the list and never prints)."""
    _deprecated('uarray_to_latex', 'ufloat_to_latex')

    output = ufloat_to_latex(*array, digit=digit, fmt=format, style=style)
    if only_return:
        return output
    else:
        for s in output:
            print(s)


# path config -- example for saving plots to the Downloads folder
# from pathlib import Path                        # paths in operating system
#
# # The path to Downloads works the same on Windows and Linux
# downloads_dir = Path.home() / 'Downloads'
#
# # Make sure the folder exists (just in case)
# downloads_dir.mkdir(parents=True, exist_ok=True)
#
# # Example plot
# fig, ax = plt.subplots()
# ax.plot([1, 2, 3], [4, 5, 6])
#
# # Saving - Path is automatically converted to a string with the correct slashes
# output_path = downloads_dir / 'my_plot.pdf'
# fig.savefig(output_path, dpi=300, bbox_inches='tight')
#
# print(f'Plot saved to: {output_path}')
