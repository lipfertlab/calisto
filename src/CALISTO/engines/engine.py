#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
from pathlib import Path
from copy import copy, deepcopy

import sys

from .. import tweezepy as tp
from enum import Enum
import pandas as pd
from PySide6.QtCore import Signal, QObject
import yaml
import numpy as np
from warnings import warn
from collections.abc import MutableMapping
from .mtstats import mean_with_error, skewnorm_mle_fit
from .reference_engine import noise_prior


class FileType(Enum):
    PLAINTEXT = 0
    CSV = 1
    HDF5 = 2


class BeadType(Enum):
    MAGNETIC = 0
    REFERENCE = 1

    def __str__(self):
        mapping = {
            BeadType.MAGNETIC: "Magnetic",
            BeadType.REFERENCE: "Reference",
        }
        return mapping.get(self, self.name)


class TetherType(Enum):
    NICKED = 0
    SUPERCOILABLE = 1
    DOUBLETETHERED = 2
    # OFF_CENTER = 3
    NO_TETHER = 3

    def __str__(self):
        mapping = {
            TetherType.NICKED: "Nicked",
            TetherType.SUPERCOILABLE: "Supercoilable",
            TetherType.DOUBLETETHERED: "Multiple Tethered",
            # TetherType.OFF_CENTER: "Off-Center Attached",
            TetherType.NO_TETHER: "No Tether",
        }
        return mapping.get(self, self.name)


class AttachmentType(Enum):
    ONCENTER = 0
    OFFCENTER = 1

    def __str__(self):
        mapping = {
            AttachmentType.ONCENTER: "On-Center",
            AttachmentType.OFFCENTER: "Off-Center",
        }
        return mapping.get(self, self.name)


class TestResult(Enum):
    PASSED = 0
    FAILED = 1
    NOT_TESTED = 2
    INCLUDED_BY_USER = 3
    EXCLUDED_BY_USER = 4
    INCLUDED_BY_USER_TRACEPLOTTER = 5
    EXCLUDED_BY_USER_TRACEPLOTTER = 6
    INCLUDED_BY_USER_CALIBRATION = 7
    EXCLUDED_BY_USER_CALIBRATION = 8
    INCLUDED_BY_USER_REFPLOTTER = 9
    EXCLUDED_BY_USER_REFPLOTTER = 10
    INCLUDED_BY_ALGO_REFPLOTTER = 11
    EXCLUDED_BY_ALGO_REFPLOTTER = 12
    EXCLUDED_BY_OFFSET_FILTER = 13
    INCLUDED_BY_USER_ROTATION = 14
    EXCLUDED_BY_USER_ROTATION = 15
    INCLUDED_BY_USER_OFFSETS = 16
    EXCLUDED_BY_USER_OFFSETS = 17

    def __str__(self):
        mapping = {
            TestResult.PASSED: "Passed",
            TestResult.FAILED: "Failed",
            TestResult.NOT_TESTED: "Included as Default",
            TestResult.INCLUDED_BY_USER: "Included by User",
            TestResult.EXCLUDED_BY_USER: "Excluded by User",
            TestResult.INCLUDED_BY_USER_TRACEPLOTTER: "Included by User (Choose & Plot Traces)",
            TestResult.EXCLUDED_BY_USER_TRACEPLOTTER: "Excluded by User (Choose & Plot Traces)",
            TestResult.INCLUDED_BY_USER_CALIBRATION: "Included by User (Forces per Bead)",
            TestResult.EXCLUDED_BY_USER_CALIBRATION: "Excluded by User (Forces per Bead)",
            TestResult.INCLUDED_BY_USER_REFPLOTTER: "Included by User (Suitable Reference Bead)",
            TestResult.EXCLUDED_BY_USER_REFPLOTTER: "Excluded by User (Suitable Reference Bead)",
            TestResult.INCLUDED_BY_ALGO_REFPLOTTER: "Included by Algorithm (Suitable Reference Bead)",
            TestResult.EXCLUDED_BY_ALGO_REFPLOTTER: "Excluded by Algorithm (Suitable Reference Bead)",
            TestResult.EXCLUDED_BY_OFFSET_FILTER: "Excluded by Offset Filter",
            TestResult.INCLUDED_BY_USER_ROTATION: "Included by User (Rotation Plot)",
            TestResult.EXCLUDED_BY_USER_ROTATION: "Excluded by User (Rotation Plot)",
            TestResult.INCLUDED_BY_USER_OFFSETS: "Included by User (Offsets)",
            TestResult.EXCLUDED_BY_USER_OFFSETS: "Excluded by User (Offsets)",
        }
        return mapping.get(self, self.name)


class StateManager(QObject):
    stateChanged = Signal(dict)

    def __init__(self, initial_state=None):
        super().__init__()
        self._state = initial_state if initial_state is not None else {}

        if self._state.get("bead_specs") is None:
            self._state["bead_specs"] = pd.DataFrame(
                columns=["Type", "Tether Type", "Offset", "Test Result", "Include"]
            )

    def set_state(self, key, value):
        if key in {"bead_pos", "plateaus", "mag_pos"}:
            self._measurement_source_revision = getattr(self, "_measurement_source_revision", 0) + 1
        if key in {"bead_pos", "mag_pos"}:  # raw data, as opposed to the plateaus cut from it
            self._measurement_data_revision = getattr(self, "_measurement_data_revision", 0) + 1
        self._state[key] = value
        self._state["last_modified"] = key
        self.stateChanged.emit(self._state)

    def get_state(self, key, default=None):
        return self._state.get(key, default)

    def delete_state(self, key):
        if key in self._state:
            del self._state[key]
            self._state["last_modified"] = key
            self.stateChanged.emit(self._state)

    # @property
    def keys(self):
        return self._state.keys()


def load_config(fpath):
    # load yaml file
    with open(fpath, "r") as f:
        config = yaml.safe_load(f)
    return config


def process_motor_data_position_units(magpos, state_manager):
    const = state_manager.get_state("config")[state_manager.get_state("config_setup")][
        "magnet_position_to_millimeters"
    ]
    return magpos * const


def process_motor_data_time_units(magtime, state_manager):
    const = state_manager.get_state("config")[state_manager.get_state("config_setup")][
        "magnet_time_to_seconds"
    ]
    return magtime * const


def process_bead_data_position_units(pos, state_manager, *, copy=True):
    constxy = state_manager.get_state("config")[
        state_manager.get_state("config_setup")
    ]["bead_xy_position_to_nanometers"]
    constz = state_manager.get_state("config")[state_manager.get_state("config_setup")][
        "bead_z_position_to_nanometers"
    ]
    rpos = pos.copy() if copy else pos
    rpos[:, :, 0] *= constxy
    rpos[:, :, 1] *= constxy
    rpos[:, :, 2] *= constz
    return rpos


def process_bead_data_time_units(time, state_manager):
    const = state_manager.get_state("config")[state_manager.get_state("config_setup")][
        "bead_time_to_seconds"
    ]
    return time * const


PENDULUMS = ("short", "long")


def water_viscosity(temperature):
    """Viscosity of water (pN s/nm^2) at `temperature` (K): Kestin, Sokolov & Wakeham (1978)
    J. Phys. Chem. Ref. Data 7:941, log10(eta/eta20) = (20 - t)/(t + 96) (1.2364 - 1.37e-3 (20 - t)
    + 5.7e-6 (20 - t)^2), eta20 = 1.0020 mPa s, t in deg C (0.1 % from 0 to 100 deg C)."""
    t = float(temperature) - 273.15
    d = 20.0 - t
    return 1.0020e-9 * 10 ** (d / (t + 96.0) * (1.2364 - 1.37e-3 * d + 5.7e-6 * d * d))


def check_pendulum(pendulum):
    """Short pendulum (the axis along the field) or long pendulum (perpendicular to it; Daldrop 2015)."""
    if pendulum not in PENDULUMS:
        raise ValueError(f"Unknown pendulum: {pendulum!r}")
    return pendulum


def force_from(kappa, extension, extension_error, lever=(0.0, 0.0, 0.0)):
    """[F, u(F)] with F = kappa (extension + R'), lever = (R', u(R'), cov(kappa, R')).
    R' is 0 (short pendulum) or the bead radius (long pendulum): the nominal one, taken as known, or the
    one fitted with kappa (with its error and its covariance with kappa)."""
    R, R_error, cov = lever
    length = extension + R
    force = kappa[0] * length
    variance = (length * kappa[1]) ** 2 + kappa[0] ** 2 * (extension_error ** 2 + R_error ** 2) \
        + 2 * kappa[0] * length * cov
    return np.array([force, np.sqrt(variance) if variance >= 0 else np.nan])


class SingleBeadMeasurement:

    def __init__(
        self,
        fs,
        ax,
        trace,
        radius=500.0,
        refbead=False,
        ref_subtracted=False,
        offset_subtracted=False,
        kT=4.1,
        pendulum="short",
        radius_fit=None,
    ):
        self.fs = float(fs)
        self.radius_fit = radius_fit  # (CV, eta) on the long pendulum: R fitted with a log-normal prior
        self.ax = int(ax)
        self.radius = float(radius)
        self.kT = float(kT)
        self.pendulum = check_pendulum(pendulum)
        self.trace = trace
        self.refbead = bool(refbead)
        self.ref_subtracted = bool(ref_subtracted)
        self.offset_subtracted = bool(offset_subtracted)
        self.good = True

        if not isinstance(self.trace, np.ndarray):
            self.trace = np.array(self.trace)

        assert len(self.trace.shape) == 2
        assert self.trace.shape[0] == 3

        self.trace[:2, :] -= np.mean(self.trace[:2, :], axis=1).reshape([2, 1])

        self.outdated = {"eom": False, "ext": False, "force": False}

        self._extension = None
        self._EoMparams = {}
        self._eom_options = None
        self.noise_prior = None  # (mu, s) on ln of the white tracking-noise variance, from the reference beads
        self._force = {}

    def copy(self):
        """Share read-only traces and retain independent completed result caches."""
        clone = copy(self)
        for name in ("outdated", "_extension", "_EoMparams", "_force"):
            setattr(clone, name, deepcopy(getattr(self, name)))
        return clone

    def subtract_reference(self, reftrace):
        if self.refbead:
            warn("Subtracting reference trace from a reference bead.")
        if self.ref_subtracted:
            raise Exception("Refenrence trace was already subtracted.")

        self.trace -= reftrace
        self.trace[:2, :] -= np.mean(self.trace[:2, :], axis=1).reshape([2, 1])

        self.ref_subtracted = True
        self.outdate()

        return self

    def outdate(self):
        self._EoMparams.clear()
        self._force.clear()
        for k in self.outdated:
            self.outdated[k] = True

    def subtract_offset(self, offset):
        offset = float(offset)
        if self.offset_subtracted:
            raise Exception("Offset was already subtracted.")

        self.trace[2] -= offset
        self.outdate()

        return self

    def get_extension(self, method="skew"):
        if method not in ["skew", "gaussian"]:
            raise Exception("Invalid method: %s" % method)
        if (
            self._extension is None
            or self.outdated["ext"]
            or self._extension["method"] != method
        ):

            # "mean" holds the extension: ξ for "skew" (the mean when ξ is not distinguishable)
            if method == "skew":
                res = skewnorm_mle_fit(self.trace[2, :])
                ext, err, skew_used = res["location"], res["location_error"], res["skew_used"]
            else:
                (ext, err), skew_used = mean_with_error(self.trace[2, :]), False
            self._extension = {"method": method, "mean": ext, "stderr": err, "skew_used": skew_used}

            self.outdated["ext"] = False

        return self._extension

    def get_EoM_parameters(self, method, correct_tracking_error=False, kT=None):
        """Calculates the parameters kappa and gamma of the Langevin
        EoM given by

        .. math::
            \\kappa x(t) = \\gamma \\dot{x}(t) + F_L(t).

        Parameters
        ----------
        method : str,
            The method to calculate the parameters, can be one of
                PSD: Power spectral density
                AV: Allan Variance
                HV: Hadamard Variance

        Raises
        ------
        TODO: Fill
        """
        assert type(method) == str
        assert method in ["PSD", "AV", "HV"]

        if self.refbead:
            raise Exception("Attempt to extract EoM parameters from reference bead")

        if not self.ref_subtracted:
            warn(
                "Reference trace is not subtracted. Mechanical drift might alter the results."
            )

        kT = self.kT if kT is None else float(kT)
        options = self.eom_options(correct_tracking_error, kT)
        if self.outdated["eom"] or self._eom_options != options:
            self._EoMparams.clear()
            self._force.clear()
        self._eom_options = options

        if method not in self._EoMparams.keys():
            self._EoMparams[method] = self._fit(method, correct_tracking_error, kT).results
        self.outdated["eom"] = False
        if "error" in self._EoMparams[method]:  # failed fit stored by parallel_fits
            raise np.linalg.LinAlgError(self._EoMparams[method]["error"])

        kappa = [self._EoMparams[method]["k"], self._EoMparams[method]["k_error"]]
        gamma = [self._EoMparams[method]["g"], self._EoMparams[method]["g_error"]]

        return kappa, gamma, self._EoMparams[method]

    def eom_options(self, correct_tracking_error=False, kT=None):
        """What the cached PSD/AV/HV fits depend on besides the trace."""
        kT = self.kT if kT is None else float(kT)
        return (kT, correct_tracking_error, getattr(self, "noise_prior", None), getattr(self, "pendulum", "short"),
                getattr(self, "radius_fit", None))

    def lever(self, method=None):
        """Pendulum length beyond the extension, (R', u(R'), cov(kappa, R')) with F = kappa (L + R'):
        0 on the short axis; on the long axis the radius fitted by `method` (radius_fit set) or the nominal
        radius. Without a method: the nominal R' only (what the fits depend on)."""
        if getattr(self, "pendulum", "short") != "long":
            return 0.0 if method is None else (0.0, 0.0, 0.0)
        if method is None:
            return self.radius
        r = self._EoMparams.get(method, {})
        if "R" in r:
            return (r["R"], r["R_error"], r.get("k_R_cov", 0.0))
        return (self.radius, 0.0, 0.0)

    def _fit(self, method, correct_tracking_error=False, kT=None):
        """Run one PSD/AV/HV fit of this trace; return the fitted tweezepy estimator."""
        trace = self.trace[self.ax]
        if not np.isfinite(trace).all() or np.var(trace) == 0:
            raise np.linalg.LinAlgError("Trace is non-finite or has no fluctuations.")
        if method == "PSD":
            estimator = tp.PSD
        if method == "AV":
            estimator = tp.AV
        if method == "HV":
            estimator = tp.HV

        geometry = None
        if getattr(self, "pendulum", "short") == "long":  # the two-mode model needs the tether length
            L = self.get_extension()["mean"]
            if not np.isfinite(L) or L <= 0:
                raise np.linalg.LinAlgError("The long pendulum needs a positive extension.")
            geometry = (float(L), self.radius)
        # long pendulum: fit R (both drags from R and eta) with a log-normal prior from the nominal R and CV
        fit = getattr(self, "radius_fit", None)
        radius_prior = (self.radius, *fit) if geometry is not None and fit is not None else None
        try:
            est = estimator(self.trace[self.ax], fsample=self.fs)
            prior = getattr(self, "noise_prior", None)
            if prior is not None:  # white tracking noise fitted with its prior from the reference beads
                est.mlefit(radius=self.radius, kT=kT, noise_prior=prior, long_pendulum_geometry=geometry,
                           radius_prior=radius_prior)
            else:
                est.mlefit(radius=self.radius, tracking_error=correct_tracking_error, kT=kT,
                           long_pendulum_geometry=geometry, radius_prior=radius_prior)
        except (ZeroDivisionError, ValueError, FloatingPointError) as error:
            # e.g. a plateau too short for AV/HV; callers treat LinAlgError as one failed fit
            raise np.linalg.LinAlgError(f"Fit failed: {error}") from error
        if not getattr(est, "success", True):
            raise np.linalg.LinAlgError("Fit did not converge.")
        if not np.isfinite([est.results[key] for key in ("k", "k_error", "g", "g_error")]).all():
            raise np.linalg.LinAlgError("Non-finite fit parameters or uncertainties.")
        if method == "PSD":
            est.results["k"] = np.abs(
                est.results["k"]
            )  # PSD is quadratic in kappa, take the positive value
        return est

    def plateau_record(self, method):
        """Everything one fit of this plateau is based on, for inspection.

        Refits on every call (the PSD data has N/2 points, too large to keep for
        every bead and plateau). A failed fit gives status "fit failed" and the
        reason, with the trace still included. With reference beads the fit includes the white
        tracking noise (e, e_error in nm per frame; noise_pull against its prior), else these are NaN.
        """
        trace = self.trace[self.ax]
        ext = self.get_extension()
        record = {
            "method": method, "axis": self.ax, "fs": self.fs, "n_samples": trace.size,
            "duration": trace.size / self.fs, "trace": trace, "z_trace": self.trace[2],
            "extension": ext["mean"], "extension_error": ext["stderr"],
            "status": "fitted", "reason": "",
        }
        try:
            kappa, _, _ = self.get_EoM_parameters(method)  # cached values the forces use
            est = self._fit(method, kT=self.kT)  # same deterministic fit, kept for its curves
        except np.linalg.LinAlgError as error:
            record.update(status="fit failed", reason=str(error))
            return record
        force = self.get_force(method)
        record.update({key: est.data[key] for key in ("x", "y", "yerr", "yfit", "residuals")})
        record.update({key: est.results[key] for key in ("g", "g_error", "chi2", "redchi2", "p-value")})
        record.update(k=kappa[0], k_error=kappa[1], force=force[0], force_error=force[1],
                      n_points=len(est.data["x"]))
        record.update({key: est.results.get(key, np.nan) for key in ("e", "e_error", "noise_pull")})
        record.update({key: est.results.get(key, np.nan) for key in ("R", "R_error", "radius_pull")})
        return record

    def get_force(self, method, correct_tracking_error=False):

        assert type(method) == str
        assert method in ["PSD", "AV", "HV"]

        kappa, _, _ = self.get_EoM_parameters(method, correct_tracking_error)
        if method not in self._force.keys() or self.outdated["force"]:
            zpos = self.get_extension()
            self._force[method] = force_from(kappa, zpos["mean"], zpos["stderr"], self.lever(method))

            self.outdated["force"] = False

        return self._force[method]


class MultiBeadMeasurement(MutableMapping):
    """
    A class used to represent a measurement.

    A measurement is defined by a fixed magnet position and
    the traces (time series) of the beads that have been tracked.

    ...

    Attributes
    ----------
    fs : float
        Sampling frequency in Hz

    mag_pos : float
        Magnet position(mm) of the magnetic tweezer

    mag_rot : float
        Magnet rotation(turns) of the magnetic tweezer

    ax : int
        Force measurement axis, the axis parallel to the B-field.

    traces : numpy.ndarray
        3D array of bead traces in nm. First index represents the bead,
        second index represents the axis and the third index
        represents the time.

    reference_traces : numpy.ndarray, optional
        3D array of reference bead traces in nm. First index represents
        the bead, second index represents the axis and the third index
        represents the time.

    bead_radius : float, optional
        The radius of the beads in nm. (default is 500)

    Methods
    -------
    TODO: Fill
    """

    def __init__(
        self,
        fs,
        mag_pos,
        mag_rot,
        ax,
        traces,
        bead_ids=None,
        refbead_ids=None,
        bead_radius=500.0,
        kT=4.1,
        pendulum="short",
        radius_fit=None,
    ):

        self.fs = float(fs)
        self.pendulum = check_pendulum(pendulum)
        self.radius_fit = radius_fit  # (CV, eta): fit R on the long pendulum, see SingleBeadMeasurement
        self.mag_pos = float(mag_pos)
        self.mag_rot = float(mag_rot)
        self.ax = int(ax)
        self.radius = float(bead_radius)
        self.kT = float(kT)

        assert type(traces) == np.ndarray
        assert len(traces.shape) == 3

        self.nbeads = traces.shape[0]

        if bead_ids is None:
            self.bead_ids = np.arange(self.nbeads)
        else:
            assert hasattr(bead_ids, "__iter__")
            assert len(bead_ids) == self.nbeads
            self.bead_ids = bead_ids

        self.traces = traces
        self.traces[:, :2, :] -= np.mean(self.traces[:, :2, :], axis=2).reshape(
            [-1, 2, 1]
        )

        self.bead = {}

        for id, trace in zip(self.bead_ids, self.traces):
            self.bead[id] = SingleBeadMeasurement(self.fs, self.ax, trace, self.radius, kT=self.kT,
                                                  pendulum=self.pendulum, radius_fit=self.radius_fit)

        self.ref_subtracted = False
        self.refbead_ids = refbead_ids
        self.reference_traces = []
        if isinstance(self.refbead_ids, int):
            self.bead[self.refbead_ids].refbead = True
            self.reference_traces = self.bead[self.refbead_ids].trace
        elif hasattr(self.refbead_ids, "__iter__"):
            for rid in self.refbead_ids:
                self.bead[rid].refbead = True
                self.reference_traces.append(self.bead[rid].trace)

        self.reference_traces = np.array(self.reference_traces)

        self.extension = {}
        self.kappa = {}
        self.force = {}
        self.gamma = {}
        self.fit_failures = {}

    def copy(self):
        """Return a lightweight copy suitable for independent computation.

        Trace arrays (which are never mutated by force computation) are
        shared, while all mutable result dicts are freshly allocated so
        the copy can be computed on a worker thread without racing the
        original.
        """
        clone = copy(self)
        for name in ("extension", "kappa", "force", "gamma", "fit_failures"):
            setattr(clone, name, deepcopy(getattr(self, name)))
        clone.bead = {bid: bead.copy() for bid, bead in self.bead.items()}

        return clone

    def __getitem__(self, id):
        return self.bead[id]

    def __setitem__(self, id, value):
        if not isinstance(value, SingleBeadMeasurement):
            raise TypeError("The value must be a SingleBeadMeasurement.")
        if id not in self.bead.keys():
            self.nbeads += 1
        self.bead[id] = value

    def __delitem__(self, id):
        del self.bead[id]
        self.nbeads -= 1

    def __iter__(self):
        return iter(self.bead.items())

    def __len__(self):
        return self.nbeads

    def set_ref_bead(self, bid):
        if not self.bead[bid].refbead:
            self.bead[bid].refbead = True
            self.refbead_ids.append(bid)
            self.reference_traces.append(self.bead[bid].trace)

    def get_extensions(self, recalculate=False, onlygoodbeads=True):
        selection = (onlygoodbeads, tuple((bid, bead.good) for bid, bead in self.bead.items()))
        if not self.extension or recalculate or getattr(self, "_extension_selection", None) != selection:
            self._extension_selection = selection
            exts = []
            exts_e = []
            for bead in self.bead.values():
                if (not bead.refbead) and ((not onlygoodbeads) or bead.good):
                    ext = bead.get_extension()
                    exts.append(ext["mean"])
                    exts_e.append(ext["stderr"])

            exts = np.array(exts)
            exts_e = np.array(exts_e)
            self.extension["mean"] = exts

            self.extension["stderr"] = exts_e
            self.extension["stdev"] = self.extension[
                "stderr"
            ]  # yes, this is wrong, but this is here for compatibility with older versions
        return self.extension

    def get_EoM_parameters(
        self, method, correct_tracking_error=False, onlygoodbeads=True
    ):
        """Calculates the parameters kappa and gamma of the Langevin
        EoM given by

        .. math::
            \\kappa x(t) = \\gamma \\dot{x}(t) + F_L(t).

        Parameters
        ----------
        method : str,
            The method to calculate the parameters, can be one of
                PSD: Power spectral density
                AV: Allan Variance
                HV: Hadamard Variance

        Raises
        ------
        TODO: Fill
        """
        assert type(method) == str
        assert method in ["PSD", "AV", "HV"]

        kappas = []  # kappa, kappa_error
        gammas = []  # gamma, gamma_error

        for bid, bead in self.bead.items():
            if bead.refbead or not ((not onlygoodbeads) or bead.good):
                continue
            try:
                kappa, gamma, _ = bead.get_EoM_parameters(method, correct_tracking_error)
                self.fit_failures.pop((method, bid), None)
            except np.linalg.LinAlgError as error:
                self.fit_failures[method, bid] = str(error)
                kappa = gamma = [np.nan, np.nan]
            kappas.append(kappa)
            gammas.append(gamma)

        self.kappa[method] = kappas
        self.gamma[method] = gammas

        return self.kappa[method], self.gamma[method]

    def get_forces(self, method, recalculate=False, onlygoodbeads=True):

        assert type(method) == str
        assert method in ["PSD", "AV", "HV"]

        selection = (onlygoodbeads, tuple((bid, bead.good) for bid, bead in self.bead.items()))
        if getattr(self, "_force_selection", None) != selection:
            self.force.clear()
        self._force_selection = selection
        if method not in self.force or recalculate:
            kappas, _ = self.get_EoM_parameters(method, onlygoodbeads=onlygoodbeads)
            zpos = self.get_extensions(onlygoodbeads=onlygoodbeads)
            self.force[method] = np.empty_like(kappas)
            beads = [b for b in self.bead.values() if not b.refbead and ((not onlygoodbeads) or b.good)]
            for bead, kappa, force, z_m, z_e in zip(
                beads, kappas, self.force[method], zpos["mean"], zpos["stderr"]
            ):
                force[:] = force_from(kappa, z_m, z_e, bead.lever(method))

        return self.force[method]

    def _subtract_global_reftrace(self, idx):
        self.traces -= self.reference_traces[idx]

    def _subtract_mean_reftrace(self):
        meanreftrace = np.mean(self.reference_traces, axis=0)
        self.traces -= meanreftrace

    def subtract_reference(self, onlygoodbeads=False, onlygoodref=True):
        """Subtracts the reference trace from the bead traces"""
        assert self.ref_subtracted == False

        if len(self.reference_traces.shape) == 2:
            reftrace = self.reference_traces
        elif len(self.reference_traces.shape) == 3:
            reftraces = self.reference_traces
            if onlygoodref:
                goodrefmask = np.array(
                    [self.bead[rid].good for rid in self.refbead_ids]
                )
                reftraces = reftraces[goodrefmask]
            if len(self.reference_traces.shape) == 2:
                reftrace = reftraces
            else:
                reftrace = np.mean(reftraces, axis=0)
        else:
            raise Exception("Reference trace parsing error.")

        refs = reftraces if len(self.reference_traces.shape) == 3 else reftrace[None]
        self.noise_prior = noise_prior(refs[:, self.ax, :])
        for bead in self.bead.values():
            if not bead.refbead and ((not onlygoodbeads) or bead.good):
                bead.subtract_reference(reftrace)
                bead.noise_prior = self.noise_prior

        self.ref_subtracted = True


def record_data_file(state_manager, role, path, file_type=None):
    """Remember which file was loaded for `role`, for the session file."""
    files = dict(state_manager.get_state("data_files") or {})
    files[role] = {"path": str(Path(path).resolve()), "type": file_type.name if file_type else None}
    if role == "hdf":
        files.pop("trace", None), files.pop("motor", None)
    elif role in ("trace", "motor"):
        files.pop("hdf", None)
    elif role == "rotation_hdf":
        files.pop("rotation_trace", None), files.pop("rotation_motor", None)
    elif role in ("rotation_trace", "rotation_motor"):
        files.pop("rotation_hdf", None)
    state_manager.set_state("data_files", files)
