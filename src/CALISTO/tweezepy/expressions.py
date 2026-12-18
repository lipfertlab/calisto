import autograd.numpy as np
"""
Closed-form expressions for the expected AV and PSD of a bead trajectory.
"""

def SMMAV(t,ts,g,k,e,kT = 4.1):
    """
    Analytical function for the AV of a trapped bead.
    Eq. 17 from Lansdorp et al. (2012) for the single-molecule allan variance.

    Parameters
    ----------
    t : array
        taus.
    ts : float
        Sampling time.
    g : float
        drag coefficient.
    k : float
        spring constant.
    e : float
        tracking error.
    kT : float
        Thermal energy in pN nm. Default value is 4.1

    Returns
    -------
    oav : array
        theoretical allan variance.

    """
    tc = np.true_divide(g,k)
    oav = 2.*kT*tc/(k*t) * (1. + 2. * (tc/t)*np.exp(-t/tc) - (tc/(2.*t))*np.exp(-2.*t/tc) - 3.*tc/(2.*t)) + pow(e,2)*ts/t
    return oav

def SMMHV(t,ts,g,k,e,kT = 4.1):
    """
    Analytical function for the HV of a trapped bead.
    An equation derived by AU

    Parameters
    ----------
    t   : array
        taus.
    ts  : float
        Sampling time.
    g   : float
        drag coefficient.
    k   : float
        spring constant.
    e   : float
        white tracking error.
    kT  : float
        Thermal energy in pN nm. Default value is 4.1

    Returns
    -------
    oav : array
        theoretical allan variance.

    """
    tc = np.true_divide(g,k)
    ohv = 2.*kT*tc/(k*t) * (1. + 2.5 * (tc/t)*np.exp(-t/tc) - (tc/t)*np.exp(-2.*t/tc) + (tc/(6.*t))*np.exp(-3.*t/tc) - 5.*tc/(3.*t))
    if np.ndim(e) == 0:  # white tracking noise, e = standard deviation per frame (same term as the AV)
        ohv += e*e*ts/t
    else:
        ohv += HV_noise(t,ts,*e)
    return ohv

def SMMHV_noise(t,ts,g,k,e, e_1, e_2,kT = 4.1):
    """
    Analytical function for the HV of a trapped bead.
    An equation derived by AU

    Parameters
    ----------
    t   : array
        taus.
    ts  : float
        Sampling time.
    g   : float
        drag coefficient.
    k   : float
        spring constant.
    e   : float
        white tracking error.
    e_1 : float
        pink tracking error.
    e_2 : float
        brown tracking error.
    kT  : float
        Thermal energy in pN nm. Default value is 4.1

    Returns
    -------
    ohv : array
        theoretical hadamard variance.

    """
    tc = np.true_divide(g,k)
    ohv = 2.*kT*tc/(k*t) * (1. + 2.5 * (tc/t)*np.exp(-t/tc) - (tc/t)*np.exp(-2.*t/tc) + (tc/(6.*t))*np.exp(-3.*t/tc) - 5.*tc/(3.*t)) + e*e*ts/t + np.log(256/27) * e_1*e_1 + (2. * np.pi*np.pi / 3.) * e_2* e_2 * t / ts  # = HV_noise(t, ts, e_2²/ts, e_1², e²·ts)
    return ohv

def HV_noise(t,ts,h_m2,h_m1,h0):
    """
    Analytical function for the HV of power-law noise.
    TODO: Add reference

    Parameters
    ----------
    t   : array
        taus.
    ts  : float
        Sampling time.
    h_m2 : float
        violet tracking error.
    h_m1 : float
        blue tracking error.
    h0   : float
        white tracking error.
    h1   : float
        pink tracking error.
    h2   : float
        brown tracking error.

    Returns
    -------
    ohv : array
        theoretical hadamard variance.

    """
    fs = 1/ts
    ohv = 0.5*h0/t + 0.5 * np.log(256/27) * h_m1 + (np.pi*np.pi / 3.) * h_m2 * t #+ 5. * h2 * fs / (6. * (np.pi * t)**2) + (5. * h1  / (6. * (np.pi**3 * t)**2)) * (np.euler_gamma + 0.1 * np.log(48) + np.log(fs * np.pi * t) )
    return 2*ohv
def lansdorpPSD(f,fs,g,k,e,kT = 4.1):
    """
    Analytical function for the PSD of a trapped bead with aliasing and lowpass filtering.
    Eq. 7 in Lansdorp et al. (2012).

    Parameters
    ----------
    f : array-like
        frequency.
    fs : float
        Acquisition frequency.
    g : float
        drag coefficient.
    k : float
        spring constant.
    kT : float
        Thermal energy in pN nm, defaults to 4.1

    Returns
    -------
    PSD : array
        theoretical power spectral density.
    """
    tc = g/k
    fc = 1./tc
    PSD = 2.*kT*tc/k * (1. + 2.*tc*fs*np.sin(np.pi*f/fs)**2 * np.sinh(fc/fs)/(np.cos(2.*np.pi*f/fs) - np.cosh(fc/fs))) + pow(e,2)/fs
    return PSD
    

def aliasPSD(f,fs,a,k,e, kT = 4.1):
    """
    Analytical function for the PSD of a trapped bead with aliasing.
    Eq. 8 in Lansdorp et al. (2012).

    Parameters
    ----------
    f : array-like
        frequency.
    fs : float
        Acquisition frequency.
    a : float
        alpha.
    k : float
        kappa.
    kT : float
        Thermal energy in pN nm. Default value is 4.1

    Returns
    -------
    PSD : array
        theoretical power spectral density.
    """
    return kT/(k*fs) * (np.sinh(k/(a*fs))/(np.cosh(k/(a*fs))-np.cos(2*np.pi*f/fs))) + pow(e,2)/fs


def wall_corrections(L, R):
    """
    Drag of a sphere of radius R whose surface is L above a wall, relative to bulk: C_par for translation
    parallel to the wall (Faxen; Daldrop 2015 SM Eq. S10) and C_phi for rotation about an axis parallel
    to the wall (SM Eq. S12, Goldman, Cox & Brenner 1967).
    """
    q = R / (L + R)
    c_par = 1. / (1. - 9. / 16. * q + q ** 3 / 8. - 45. / 256. * q ** 4 - q ** 5 / 16.)
    c_rot = 1. / (1. - 5. / 16. * q ** 3)
    return c_par, c_rot


def translational_drag(R, L, eta):
    """gamma_x = 6 pi eta R C_par(L, R) (pN s/nm for eta in pN s/nm^2, lengths in nm); Daldrop 2015 Eq. 11."""
    return 6. * np.pi * eta * R * wall_corrections(L, R)[0]


def long_pendulum_modes(g, k, L, R):
    """
    The two independent modes of a bead on the long pendulum axis (perpendicular to the field),
    whose sideways translation is coupled to its free rotation about the field axis.
    Daldrop et al. (2015) Biophys. J. 108:2550, Eqs. 11-16 and SM Eqs. S10, S12.

    The coupled Langevin equations Gamma q' = -K q + noise for q = (x, phi), with
    K = F [[1/L, -R/L], [-R/L, R^2/L + R]], F = k (L + R) and Gamma = diag(g, rho g), become two
    independent Ornstein-Uhlenbeck modes in the coordinates Gamma^(1/2) q. Mode i (eigenvalue l_i of
    Gamma^(-1/2) K Gamma^(-1/2), weight w_i = squared x component of its unit eigenvector) acts on x as a
    single trapped bead with g_i = g / w_i and k_i = l_i g_i; sum(1/k_i) = 1/k.

    Parameters
    ----------
    g : float
        Translational drag coefficient along x (pN s/nm).
    k : float
        Stiffness of the long pendulum, F / (L + R) (pN/nm).
    L : float
        Tether extension (nm): gap between the bead and the surface.
    R : float
        Bead radius (nm).

    Returns
    -------
    g1, k1, g2, k2 : the slow and the fast mode.
    """
    c_par, c_rot = wall_corrections(L, R)
    rho = 4. / 3. * R ** 2 * c_rot / c_par  # g_phi / g = 8 pi eta R^3 C_phi / (6 pi eta R C_par)
    F = k * (L + R)
    a = F / (L * g)
    d = F * (R * R / L + R) / (rho * g)
    b2 = (F * R / L) ** 2 / (rho * g * g)
    mean, root = (a + d) / 2., np.sqrt(((a - d) / 2.) ** 2 + b2)
    l1, l2 = mean - root, mean + root
    w1 = (a - l2) / (l1 - l2)
    g1, g2 = g / w1, g / (1. - w1)
    return g1, l1 * g1, g2, l2 * g2


def long_pendulum(func, L, R):
    """
    Long-pendulum version of a single-trap expression func(x, s, g, k, e, kT) (lansdorpPSD, SMMAV,
    SMMHV): the sum over the two modes of long_pendulum_modes, with the tracking noise counted once.
    radius (keyword) replaces R when the radius is a fit parameter.
    PSD, AV and HV are linear in the autocorrelation, which is the sum of the modes' autocorrelations.
    """
    def two_modes(x, s, g, k, e, kT=4.1, radius=None):
        g1, k1, g2, k2 = long_pendulum_modes(g, k, L, R if radius is None else radius)
        return func(x, s, g1, k1, e, kT=kT) + func(x, s, g2, k2, 0., kT=kT)
    return two_modes
