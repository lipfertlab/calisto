# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
from scipy.fft import next_fast_len
from scipy.optimize import minimize
from scipy.special import log_ndtr

MIN_SAMPLES = 50  # below this a skew cannot be told from noise
SIGNIFICANCE = 3.0  # ξ replaces the mean only if the sample skewness exceeds this many standard errors


def integrated_autocorr_time(x):
    """Integrated autocorrelation time of x in samples (1 for uncorrelated data).

    Sokal's automatic window: sum the autocorrelation up to the first lag M with M >= 5 tau.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = x.size
    nfft = next_fast_len(2 * n)
    f = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(f * np.conj(f), nfft)[:n]
    if acf[0] <= 0:
        return 1.0
    taus = 2.0 * np.cumsum(acf / acf[0]) - 1.0
    window = np.arange(n) >= 5.0 * taus
    m = np.argmax(window) if window.any() else n - 1
    return max(float(taus[m]), 1.0)


def mean_with_error(data):
    """Mean of a correlated trace and its standard error."""
    z = np.asarray(data, dtype=float)
    z = z[np.isfinite(z)]
    if z.size < 2:
        return float(np.mean(z)) if z.size else np.nan, np.nan
    err = np.std(z) * np.sqrt(integrated_autocorr_time(z) / z.size)
    return float(np.mean(z)), float(err)


def _moment_start(u):
    """Method-of-moments skew-normal parameters of standardized data."""
    g = np.clip(np.mean(u**3), -0.99, 0.99)
    c = np.cbrt(2 * abs(g) / (4 - np.pi))
    d = np.sign(g) * np.sqrt(np.pi / 2) * c / np.sqrt(1 + c * c)  # δ·√(2/π)·√(π/2)
    a = d / np.sqrt(max(1 - d * d, 1e-6))
    scale = 1 / np.sqrt(1 - 2 * d * d / np.pi)
    return a, -scale * d * np.sqrt(2 / np.pi), scale


def _scores(u, theta):
    """Per-sample gradient of the skew-normal log-density with respect to (a, ξ, ω)."""
    a, xi, om = theta
    t = (u - xi) / om
    r = np.exp(-0.5 * (a * t) ** 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(a * t))  # φ(at)/Φ(at)
    return np.column_stack((r * t, (t - a * r) / om, (t * t - 1 - a * r * t) / om))


def _neg_loglik(p, u):
    """Mean negative log-likelihood and gradient in (a, ξ, log ω)."""
    a, xi, om = p[0], p[1], np.exp(p[2])
    t = (u - xi) / om
    nll = -np.mean(np.log(2) - np.log(om) - 0.5 * t * t - 0.5 * np.log(2 * np.pi) + log_ndtr(a * t))
    g = -_scores(u, (a, xi, om)).mean(axis=0)
    g[2] *= om
    return nll, g


def _influence(u, theta, step=1e-6):
    """Per-sample influence functions of the MLE (sandwich estimator) for (a, ξ, ω)."""
    hess = np.empty((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = step * max(abs(theta[j]), 1.0)
        hess[:, j] = (_scores(u, theta + e).mean(axis=0) - _scores(u, theta - e).mean(axis=0)) / (2 * e[j])
    return _scores(u, theta) @ np.linalg.inv(-hess).T


def skewnorm_mle_fit(data):
    """Extension of a plateau: the skew-normal location ξ, or the mean when the skew is not measurable.

    ξ replaces the mean only if the sample skewness differs from 0 by more than SIGNIFICANCE
    standard errors; otherwise ξ rests on a skew that cannot be measured and the mean (= ξ at zero
    skew) is returned. The test uses the skewness, not ξ, because the skew-normal's information
    matrix is singular at zero shape, so ξ's own error is unreliable exactly there.

    The fit starts from the method-of-moments estimate. Starting at shape 0 with ξ = mean is a
    stationary point of the likelihood, so an optimizer started there never leaves it.

    Standard errors use the sandwich estimator (mean: plain) with the integrated autocorrelation
    time of the influence function, so correlated frames are not counted as independent.
    """
    z = np.asarray(data, dtype=float)
    z = z[np.isfinite(z)]
    mean, mean_err = mean_with_error(z)
    sd = float(np.std(z)) if z.size else 0.0
    res = {"shape": 0.0, "location": mean, "location_error": mean_err, "scale": sd,
           "success": False, "skew_used": False}
    if z.size < MIN_SAMPLES or sd == 0:
        return res

    u = (z - mean) / sd
    h3 = u**3 - 3 * u  # influence function of the sample skewness at a Gaussian
    skew_err = np.std(h3) * np.sqrt(integrated_autocorr_time(h3) / u.size)
    if abs(np.mean(u**3)) <= SIGNIFICANCE * skew_err:
        res["success"] = True
        return res

    a0, xi0, om0 = _moment_start(u)
    with np.errstate(all="ignore"):
        opt = minimize(_neg_loglik, (a0, xi0, np.log(om0)), args=(u,), jac=True, method="L-BFGS-B")
        theta = np.array([opt.x[0], opt.x[1], np.exp(opt.x[2])])
        try:
            psi_xi = _influence(u, theta)[:, 1]
        except np.linalg.LinAlgError:
            return res
    if not (opt.success and np.all(np.isfinite(psi_xi))):
        return res
    xi_err = np.std(psi_xi) * np.sqrt(integrated_autocorr_time(psi_xi) / u.size)
    res.update(shape=float(theta[0]), location=float(mean + sd * theta[1]),
               location_error=float(sd * xi_err), scale=float(sd * theta[2]),
               success=True, skew_used=True)
    return res
