# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Self-consistency of the fitted drag coefficient γ across the plateaus of one bead.

Along the field the bead moves as a sphere translating parallel to the surface
(Daldrop et al., Biophys. J. 108:2550 (2015), Eq. 6), so γ(ξ) = γ*·C∥(ξ + R),
with C∥ Faxén's law (Daldrop et al. Supporting Material Eq. S10, identical to
Schäffer, Nørrelykke & Howard, Langmuir 23:3654 (2007), Eq. 5) and ξ + R the
height of the bead centre above the surface. γ* is estimated from the bead
itself, so no viscosity or temperature is needed.

Per method: γ* = median(γᵢ / C∥); a plateau is inside when
|γᵢ / (γ*·C∥) − 1| ≤ 2σ, with σ the relative uncertainty of R·C∥(ξ + R) caused
by the bead-radius CV (GUM, JCGM 100:2008, Eq. 10). Plateaus excluded from the
analysis, and plateaus where Faxén's law is not valid (ξ ≤ 0 or C∥ > 1.7;
Goldman, Cox & Brenner 1967), are not counted; a failed fit counts as outside.
A method passes when more than 90 % of its plateaus are inside; a bead passes
when at least 2 methods pass.
"""
import numpy as np

DEFAULT_CV = 0.05     # relative bead-radius spread; manufacturers mostly quote 5 %
C_MAX = 1.7           # validity limit of Faxén's law
N_SIGMA = 2
MIN_INSIDE = 0.9      # a method passes when more than this share is inside
MIN_METHODS = 2       # a bead passes when at least this many methods pass


def faxen(xi, radius):
    """C∥ for a sphere of radius R whose surface is ξ above the wall; NaN where ξ ≤ 0."""
    xi = np.asarray(xi, dtype=float)
    q = radius / (np.where(xi > 0, xi, np.nan) + radius)
    return 1 / (1 - 9 / 16 * q + q ** 3 / 8 - 45 / 256 * q ** 4 - q ** 5 / 16)


def band(xi, radius, cv=DEFAULT_CV):
    """Relative half-width N_SIGMA·σ of R·C∥(ξ + R) for u(R) = cv·R."""
    dr = 1e-6 * radius
    f = lambda r: r * faxen(xi, r)
    return N_SIGMA * np.abs((f(radius + dr) - f(radius - dr)) / (2 * dr)) * cv * radius / f(radius)


def method_check(xi, gamma, radius, cv=DEFAULT_CV, use=None):
    """Check one method over the plateaus of a bead. NaN in gamma marks a failed fit.

    use: plateaus that count (default all). Excluded plateaus still get a ratio
    and band, for inspection, but neither set γ* nor enter the share.
    """
    xi, gamma = np.asarray(xi, dtype=float), np.asarray(gamma, dtype=float)
    c = faxen(xi, radius)
    valid = np.isfinite(c) & (c <= C_MAX)
    counted = valid & (np.ones(xi.shape, bool) if use is None else np.asarray(use, bool))
    fitted = counted & np.isfinite(gamma)
    gamma_star = np.median(gamma[fitted] / c[fitted]) if fitted.any() else np.nan
    ratio = np.where(valid, gamma / (gamma_star * c), np.nan)
    halfwidth = np.where(valid, band(xi, radius, cv), np.nan)
    inside = fitted & (np.abs(ratio - 1) <= halfwidth)
    share = inside.sum() / counted.sum() if counted.any() else 0.0
    return {"gamma_star": gamma_star, "ratio": ratio, "band": halfwidth, "valid": valid, "counted": counted,
            "inside": inside, "share": share, "passed": bool(share > MIN_INSIDE)}


def bead_check(xi, gammas, radius, cv=DEFAULT_CV, use=None):
    """gammas: {method: γ per plateau}. A method without any usable plateau does not pass."""
    methods = {m: method_check(xi, g, radius, cv, use) for m, g in gammas.items()}
    passed = sum(r["passed"] for r in methods.values()) >= MIN_METHODS
    return {"methods": methods, "passed": passed}
