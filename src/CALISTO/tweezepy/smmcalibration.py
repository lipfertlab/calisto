# -*- coding: utf-8 -*-
"""

The smmcalibration module.

Example usage:
    from tweezepy.simulations import simulate_trace
    from tweezepy.smmcalibration import AV
    trace = simulate_trace()
    av = AV(trace,100)
    av.plot()

Created on Mon May  4 11:51:23 2020

Author: Ian L. Morgan
email: ilmorgan@ucsb.edu
"""
import autograd.numpy as anp
import numpy as np


from scipy.signal import welch, detrend
from .allanvar import MIN_AVERAGED, avar, totvar
from .hadamardvar import hvar
from .MLE import MLEfit, Gamma_Distribution
from .expressions import aliasPSD, lansdorpPSD, SMMAV, SMMHV, HV_noise, long_pendulum, translational_drag


class calibration(MLEfit):
    """
    Base class for PSD and AV calibration.

    Parameters
    ----------
    trace : array
        1-D array of bead positions in nm
    fsample : float
        Sampling frequency in Hz

    Attributes
    ----------
    trace : array
        1-D array of bead positions in nm
    fsample : float
        Sampling frequency in Hz
    """

    def __init__(self, trace, fsample):
        self.trace = trace
        self.fsample = fsample

    def plot(
        self,
        fig=None,
        fig_kwgs={},
        ax_fit_kwgs={},
        ax_res_kwgs={},
        data_label=None,
        fit_label=None,
        data_color=None,
        fit_color="k",
    ):
        """
        Utility function for plotting.

        Parameters
        ----------
        fig : Figure, optional
            Matplotlibe Figure object, by default None
        fig_kwgs : dict, optional
            Figure keyword arguments, by default {}
        ax_fit_kwgs : dict, optional
            Axis keyword arguments, by default {}
        ax_res_kwgs : dict, optional
            Axis keyword arguments, by default {}
        data_label : str, optional
            Legend label for data.
        fit_label : str, optional
            Legend label for fit line.

        Returns
        -------
        fig, ax : Figure, Axes
            Figure and axes objects.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise RuntimeError("Matplotlib is required for plotting.")
        data = self.data
        if not isinstance(fig, plt.Figure):
            fig = plt.figure(figsize=(5, 5), **fig_kwgs)
        ax = fig.get_axes()
        gs = plt.GridSpec(nrows=2, ncols=1, height_ratios=[4, 1], hspace=0)
        if len(ax) == 0:
            ax.append(fig.add_subplot(gs[0], **ax_fit_kwgs))
            if "yfit" in data.keys():
                ax.append(fig.add_subplot(gs[1], **ax_res_kwgs))
                ax[1].axhline(0, c="k", **ax_res_kwgs)
                ax[1].set_ylabel(r"$\Delta$")
        # Plot data with errorbars
        eb = ax[0].errorbar(
            data["x"],
            data["y"],
            yerr=data["yerr"],
            fmt="o",
            zorder=0,
            c=data_color,
            ms=8,
            capsize=5,
            label=data_label,
        )
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        # if there is a fit plot it
        if "yfit" in data.keys():
            # Plot fit
            c = eb[0].get_color()  # get last color
            ax[0].plot(
                data["x"], data["yfit"], lw=2, label=fit_label, c=fit_color, zorder=1
            )
            if len(ax) == 2:
                ax[1].plot(data["x"], data["residuals"], c=data_color)
                ax[1].set_xscale("log")
                ax[0].get_xaxis().set_ticklabels([])
        if isinstance(self, AV):
            ax[-1].set_xlabel(r"$\tau$ (s)")
            ax[0].set_ylabel(r"$\sigma_{AV}^2$ (nm$^2$)")
        if isinstance(self, HV):
            ax[-1].set_xlabel(r"$\tau$ (s)")
            ax[0].set_ylabel(r"$\sigma_{HV}^2$ (nm$^2$)")
        if isinstance(self, PSD):
            ax[-1].set_xlabel(r"$f$ (Hz)")
            ax[0].set_ylabel(r"PSD (nm$^2$/Hz)")
        return fig, ax

    def _make_guess(self, kT=4.1, viscosity=8.94e-10, radius=530):
        """
        Estimate gamma based on Stokes drag and kappa based on equipartition theorem.

        Parameters
        ----------
        trace : np.array
            Bead positions in nm
        kT : float, optional
            Thermal energy in pN nm, by default 4.1
        viscosity : float, optional
            Dynamic viscosity of solution in pN s/nm^2, by default 8.94e-10
        radius : float, optional
            Bead radius in nm, by default 530

        Returns
        -------
        guess : list
            gamma and kappa guesses
        """
        # Make initial guess for kappa based on equipartition theorem
        kappa = kT / np.var(detrend(self.trace))
        # Make initial guess for alpha based on myone bead in water
        gamma = 6 * np.pi * viscosity * radius
        guess = [gamma, kappa]
        return guess

    def _make_noise_guess(self, noise, fsample):
        """
        Estimate noise parameters based on the noise power spectral density.
        """
        psd = PSD(noise, fsample)
        A = np.vstack(
            [np.ones_like(psd.data["x"]), 1 / psd.data["x"], 1 / psd.data["x"] ** 2]
        ).T
        w = 1 / np.sqrt(psd.data["yerr"] + 1e-8)
        A = np.einsum("i,ij->ij", w, A)
        y = psd.data["y"] * w

        guess, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        guess[guess < 0] = 0

        return list(guess[::-1])

    def _predefined(
        self,
        func,
        gamma=None,
        kappa=None,
        tracking_error=False,
        epsilon=None,
        log_noise=False,
    ):
        if log_noise:  # white tracking noise fitted as lnv = ln(e^2) (prior on lnv; e = 0 is not a stuck start)
            func2 = lambda g, k, lnv: func(g, k, anp.exp(0.5 * lnv))
        elif gamma and kappa and tracking_error:
            func2 = lambda e: func(gamma, kappa, e)
        elif gamma and tracking_error:
            func2 = lambda k, e: func(gamma, k, e)
        elif kappa and tracking_error:
            func2 = lambda g, e: func(g, kappa, e)
        elif epsilon is not None and tracking_error:
            func2 = lambda g, k: func(g, k, epsilon)
        elif gamma:
            func2 = lambda k: func(gamma, k, 0)
        elif kappa:
            func2 = lambda g: func(g, kappa, 0)
        elif tracking_error:
            func2 = lambda g, k, e: func(g, k, e)
        else:
            func2 = lambda g, k: func(g, k, 0)
        return func2

    def mlefit(
        self,
        fitfunc=None,
        cutoffs=[-np.inf, np.inf],
        tracking_error=False,
        guess=None,
        gamma=None,
        kappa=None,
        epsilon=None,
        kT=4.1,
        viscosity=8.94e-10,
        radius=530.0,
        pedantic=True,
        scale_covar=False,
        minimizer_kwargs=None,
        noise_prior=None,
        long_pendulum_geometry=None,
        radius_prior=None,
    ):
        """
        Estimate parameters and uncertainties via maximum likelihood estimation.

        Parameters
        ----------
        fitfunc : str or function, optional
            String or user defined function,
            by default 'lansdorpPSD' for PSD and 'SMMAV' for AV
        tracking_error : bool, optional
            Incorporate tracking errors, by default False
        noise_prior : (float, float), optional
            (mu, s): fit the white tracking-noise variance per frame as lnv = ln(e^2) with a normal prior
            N(mu, s) on lnv (log-normal on e^2); the fit is then the maximum a posteriori. Implies
            tracking_error; gamma, kappa and epsilon must not be fixed.
        long_pendulum_geometry : (float, float), optional
            (L, R) in nm: fit the long pendulum axis (coupled translation and rotation, two modes;
            expressions.long_pendulum) instead of a single trap. kappa is then F / (L + R) and gamma
            the translational drag along the axis. Only for the built-in SMMAV, SMMHV and lansdorpPSD.
        radius_prior : (float, float, float), optional
            (R0, cv, eta), long pendulum only: fit the bead radius instead of gamma. Both drags follow
            from R (gamma_x = 6 pi eta R C_par, gamma_phi = 8 pi eta R^3 C_phi); ln R has the normal prior
            N(ln R0, sqrt(ln(1 + cv^2))). Parameters (lnR, k, noise); results add R, R_error,
            radius_pull and the derived g, g_error. eta in pN s/nm^2.
        guess : list, optional
            Initial parameter guesses, by default None
        gamma : float, optional
            Fixed value for gamma parameter, by default None
        kappa : float, optional
            Fixed value for kappa parameter, by default None
        epsilon : float, optional
            Fixed value for epsilon parameter, by default None
        pedantic : bool, optional
            Ignore unhelpful warning messages, by default True
        kT : float, optional
            Thermal energy in pN nm, by default 4.1
        viscosity : float, optional
            Dynamic viscosity for initial parameter guesses in pN s/nm^2, by default 8.94e-10
        radius : float, optional
            Bead radius for inital parameter guesses in nm, by default 530.
        minimizer_kwargs : dict, optional
            Keyword arguments to send to scipy.optimize.minimize.
        """
        if minimizer_kwargs is None:
            minimizer_kwargs = {}

        if cutoffs:
            assert (
                len(cutoffs) == 2
            ), "cutoffs should have a lower an upper cutoff in the form of [lower,upper]."
        msk = (self.data_init["x"] >= cutoffs[0]) & (self.data_init["x"] <= cutoffs[1])
        for key, d in self.data_init.items():
            self.data[key] = d[msk]
        x = self.data["x"]
        if radius_prior is not None and long_pendulum_geometry is None:
            raise ValueError("radius_prior needs long_pendulum_geometry.")
        if long_pendulum_geometry is None:
            mode = lambda f: f
        elif fitfunc in (None, "SMMAV", "SMMHV", "lansdorpPSD"):
            mode = lambda f: long_pendulum(f, *long_pendulum_geometry)
        else:
            raise ValueError("long_pendulum_geometry needs the built-in SMMAV, SMMHV or lansdorpPSD.")

        if isinstance(self, AV):
            if not fitfunc:
                fitfunc = "SMMAV"
            if fitfunc == "SMMAV":
                ts = 1 / self.fsample
                func = base = lambda g, k, e, **r: mode(SMMAV)(x, ts, g, k, e, kT=kT, **r)
                func = self._predefined(
                    func,
                    gamma=gamma,
                    kappa=kappa,
                    tracking_error=tracking_error,
                    log_noise=noise_prior is not None,
                    epsilon=epsilon,
                )
            else:
                func = fitfunc
                if not guess:
                    raise RuntimeError(
                        "User-provided function requires initial parameter guesses."
                    )

        if isinstance(self, HV):
            if not fitfunc:
                fitfunc = "SMMHV"
            if fitfunc == "SMMHV":
                ts = 1 / self.fsample
                func = base = lambda g, k, e, **r: mode(SMMHV)(x, ts, g, k, e, kT=kT, **r)
                func = self._predefined(
                    func,
                    gamma=gamma,
                    kappa=kappa,
                    tracking_error=tracking_error,
                    log_noise=noise_prior is not None,
                    epsilon=epsilon,
                )
            elif fitfunc == "noiseHV":
                ts = 1 / self.fsample
                func = lambda h_m2, h_m1, h0: HV_noise(x, ts, h_m2, h_m1, h0)
                minimizer_kwargs.update(
                    {"bounds": [(0, np.inf), (0, np.inf), (0, np.inf)]}
                )
                if not guess:
                    guess = self._make_noise_guess(self.trace, self.fsample)
            else:
                func = fitfunc
                if not guess:
                    raise RuntimeError(
                        "User-provided function requires initial parameter guesses."
                    )

        if isinstance(self, PSD):
            # Select appropriate function
            if not fitfunc:
                fitfunc = "lansdorpPSD"

            if fitfunc == "lansdorpPSD":
                func = base = lambda g, k, e, **r: mode(lansdorpPSD)(x, self.fsample, g, k, e, kT=kT, **r)
                func = self._predefined(
                    func,
                    gamma=gamma,
                    kappa=kappa,
                    tracking_error=tracking_error,
                    log_noise=noise_prior is not None,
                    epsilon=epsilon,
                )
            elif fitfunc == "aliasPSD":
                func = lambda g, k, e: aliasPSD(x, self.fsample, g, k, e, kT=kT)
                func = self._predefined(
                    func,
                    gamma=gamma,
                    kappa=kappa,
                    tracking_error=tracking_error,
                    log_noise=noise_prior is not None,
                    epsilon=epsilon,
                )
            else:
                func = fitfunc
                if not guess:
                    raise RuntimeError(
                        "User-provided function requires initial parameter guesses."
                    )

        if noise_prior is not None and (gamma or kappa or epsilon is not None):
            raise ValueError("noise_prior needs gamma, kappa and the noise all free.")
        self.derived = None
        if radius_prior is not None:
            if fitfunc not in ("SMMAV", "SMMHV", "lansdorpPSD") or gamma or kappa or epsilon is not None:
                raise ValueError("radius_prior needs the built-in SMMAV, SMMHV or lansdorpPSD, all free.")
            R0, cv, eta = (float(v) for v in radius_prior)
            L = long_pendulum_geometry[0]
            drag = lambda lnR: translational_drag(anp.exp(lnR), L, eta)
            if noise_prior is not None:
                func = lambda lnR, k, lnv: base(drag(lnR), k, anp.exp(0.5 * lnv), radius=anp.exp(lnR))
            elif tracking_error:
                func = lambda lnR, k, e: base(drag(lnR), k, e, radius=anp.exp(lnR))
            else:
                func = lambda lnR, k: base(drag(lnR), k, 0., radius=anp.exp(lnR))
            self.derived = {"g": lambda p: drag(p[0])}
        self.func = func
        # If no guess provided, make default guess
        if not guess:
            # make default guess based on Stoke's drag and equipartition theorem
            guess = self._make_guess(kT=kT, viscosity=viscosity, radius=radius)
            if radius_prior is not None:
                guess[0] = np.log(R0)  # start at the prior centre
            if gamma:
                guess.pop(0)
            if kappa:
                guess.pop(1)
            if noise_prior is not None:
                guess.append(noise_prior[0])  # start at the prior centre
            elif tracking_error and epsilon is None:
                guess.append(0.0)
        self.guess = guess
        self.priors = {}
        if noise_prior is not None:
            self.priors["noise"] = (len(guess) - 1, float(noise_prior[0]), float(noise_prior[1]))
        if radius_prior is not None:
            self.priors["radius"] = (0, float(np.log(R0)), float(np.sqrt(np.log1p(cv ** 2))))
        MLEfit.__init__(
            self,
            pedantic=pedantic,
            scale_covar=scale_covar,
            minimizer_kwargs=minimizer_kwargs,
        )

    @property
    def data(self):
        """
        Returns dictionary of data.

        Returns
        -------
        dict
            Dictionary of data.
        """
        return self._data

    @data.setter
    def data(self, value):
        self._data = value


class AV(calibration):
    """
    A class for computing and fitting the Allan variance using maximum likelihood estimation.

    Parameters
    ----------
    trace : array
        Bead trajectory in nm.
    fsample : float
        Sampling frequency in Hz.
    taus : str, optional
        Tau interval sampling. Options are 'octave', 'decade', and 'all', by default 'octave'
    mode : str, optional
        Allan variance type, either 'avar', 'oavar', and 'totvar', by default 'oavar'.
        See allanvar module for more information.
    edf : str, optional
        Equivalent degrees of freedom for AV. Options are 'real' and 'approx', by default 'real'

    Raises
    ------
    AssertionError
        If taus, mode, or edf is not recognized.

    Examples
    --------
    >>> from tweezepy import load_trajectory, AV
    >>> trace = load_trajectory() # Load trajectory in nm
    >>> av = AV(trace, fsample = 400) # Compute overlapping AV
    >>> av.mlefit() # Perform MLE fit
    >>> print(av.results)
    """

    def __init__(self, trace, fsample, taus="octave", mode="oavar", edf="real"):
        calibration.__init__(self, trace, fsample)
        assert taus in [
            "all",
            "octave",
            "decade",
        ], "taus must be either all, octave, or decade."
        assert mode in [
            "avar",
            "oavar",
            "totvar",
        ], "mode must be either avar, oavar, or totvar."
        assert edf in ["real", "approx"], "edf must be either real or approx."
        if mode == "avar":
            taus, edfs, oavs = avar(
                trace, rate=fsample, taus=taus, edf=edf, overlapping=False
            )
        elif mode == "oavar":
            taus, edfs, oavs = avar(
                trace, rate=fsample, taus=taus, edf=edf, overlapping=True
            )
        elif mode == "totvar":
            taus, edfs, oavs = totvar(trace, rate=fsample, taus=taus, edf=edf)
        keep = len(trace) // np.rint(taus * fsample).astype(int) > MIN_AVERAGED  # too few averaged values: left out
        taus, edfs, oavs = taus[keep], edfs[keep], oavs[keep]
        self.x = taus
        self.y = oavs
        self.shape = edfs / 2
        # Probability distribution function
        self.gd = Gamma_Distribution(self.shape, self.y)
        self.yerr = self.gd.std(self.y)
        self._data = {"x": self.x, "shape": self.shape, "y": self.y, "yerr": self.yerr}
        self.data_init = self.data.copy()


class PSD(calibration, MLEfit):
    """
    A class for computing and fitting the power spectral density using maximum likelihood estimation.

    Parameters
    ----------
    trace : array
        Bead positions in nm.
    fsample : float
        Sampling frequency in Hz
    bins : int, optional
        Number of bins, by default 3

    Example
    -------
    >>> from tweezepy import load_trajectory, PSD
    >>> trace = load_trajectory() # Load trajectory in nm
    >>> psd = PSD(trace, fsample = 400) # Compute PSD using Welch's method
    >>> psd.mlefit() # Perform MLE fit
    >>> print(psd.results)
    """

    def __init__(
        self,
        trace,  # input bead trajectory
        fsample,  # input sampling frequency in Hz
        bins=3,  # input number of half-overlapping bins
    ):
        calibration.__init__(self, trace, fsample)
        N = len(trace)
        nperseg = (2.0 * N) / (bins + 1)
        f, dens = welch(trace, fsample, nperseg=nperseg, return_onesided=False)
        msk = f > 0
        f, dens = f[msk], dens[msk]
        shapes = np.full_like(f, bins)
        self.x = f
        self.shape = shapes
        self.y = dens
        # Probability distribution function
        self.gd = Gamma_Distribution(self.shape, self.y)
        self.yerr = self.gd.std(self.y)
        self._data = {"x": self.x, "shape": self.shape, "y": self.y, "yerr": self.yerr}
        self.data_init = self.data.copy()


################################################################
# Hadamard modifications start here
################################################################


class HV(calibration):
    """
    A class for computing and fitting the Hadamard variance using maximum likelihood estimation.

    Parameters
    ----------
    trace : array
        Bead trajectory in nm.
    fsample : float
        Sampling frequency in Hz.
    taus : str, optional
        Tau interval sampling. Options are 'octave', 'decade', and 'all', by default 'octave'
    mode : str, optional
        Hadamard variance type, either 'hvar', 'ohvar', and 'totvar', by default 'ohvar'.
        See hadamardvar module for more information.
    edf : str, optional
        Equivalent degrees of freedom for HV. Options are 'real' and 'approx', by default 'real'

    Raises
    ------
    AssertionError
        If taus, mode, or edf is not recognized.

    Examples
    --------
    >>> from tweezepy import load_trajectory, AV
    >>> trace = load_trajectory() # Load trajectory in nm
    >>> av = AV(trace, fsample = 400) # Compute overlapping AV
    >>> av.mlefit() # Perform MLE fit
    >>> print(av.results)
    """

    def __init__(self, trace, fsample, taus="octave", mode="ohvar", edf="real"):
        calibration.__init__(self, trace, fsample)
        assert taus in [
            "all",
            "octave",
            "decade",
        ], "taus must be either all, octave, or decade."
        assert mode in [
            "hvar",
            "ohvar",
            "totvar",
        ], "mode must be either hvar, ohvar, or totvar."
        assert edf in ["real", "approx"], "edf must be either real or approx."
        if mode == "hvar":
            taus, edfs, ohvs = hvar(
                trace, rate=fsample, taus=taus, edf=edf, overlapping=False
            )
        elif mode == "ohvar":
            taus, edfs, ohvs = hvar(
                trace, rate=fsample, taus=taus, edf=edf, overlapping=True
            )
        elif mode == "totvar":
            # taus, edfs, oavs = totvar(trace, rate = fsample, taus = taus,edf=edf)
            raise NotImplementedError
        keep = len(trace) // np.rint(taus * fsample).astype(int) > MIN_AVERAGED  # too few averaged values: left out
        taus, edfs, ohvs = taus[keep], edfs[keep], ohvs[keep]
        self.x = taus
        self.y = ohvs
        self.shape = edfs / 2
        # Probability distribution function
        self.gd = Gamma_Distribution(self.shape, self.y)
        self.yerr = self.gd.std(self.y)
        self._data = {"x": self.x, "shape": self.shape, "y": self.y, "yerr": self.yerr}
        self.data_init = self.data.copy()
