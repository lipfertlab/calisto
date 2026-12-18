# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Run the per-bead, per-plateau fits (extension, PSD, AV, HV) in worker processes.

Each fit is independent and mostly Python (autograd, scipy.stats), so threads
do not help; processes do. Results go into the beads' own caches, so all
existing code (get_force, get_forces, plateau_record) finds them there.
"""
import atexit
import multiprocessing
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
from threadpoolctl import threadpool_limits

FORCE_METHODS = ("PSD", "AV", "HV")
_pool = None
# fits already sent to the pool, shared by every caller that needs them: several pages ask for the same
# beads, and a page that restarts must not send them again (that piled up work without limit)
_inflight = {}   # key -> [future, number of callers waiting]
_inflight_lock = threading.RLock()  # re-entrant: a done callback can run at once, inside the lock


def limit_blas_threads():
    """One BLAS thread per process.

    OpenBLAS otherwise starts a thread per core for every LAPACK call, even on
    2x2 matrices; that made the fits 3-4x slower and oversubscribes the CPU
    when several processes fit at once.
    """
    threadpool_limits(1)


def _exit_with_parent(parent):
    """Worker side: end when CALISTO is gone (force quit, crash), so no orphan keeps its memory."""
    while os.getppid() == parent:
        time.sleep(2)
    os._exit(0)


def _init_worker():
    limit_blas_threads()
    if hasattr(os, "nice"):
        os.nice(10)  # background work must not slow down the GUI
    threading.Thread(target=_exit_with_parent, args=(os.getppid(),), daemon=True).start()


WORKERS = None  # fit processes; None = automatic (CPU cores - 1). Settings window: set_workers


def automatic_workers():
    return max(1, (os.cpu_count() or 2) - 1)


def set_workers(n):
    """Use `n` fit processes (None = automatic) from the next fits on; an idle pool is closed so it restarts
    with the new number, a busy one finishes its fits first and is replaced afterwards."""
    global WORKERS, _pool
    WORKERS = n
    with _inflight_lock:
        old, busy = _pool, bool(_inflight)
        if old is not None and not busy:
            _pool = None
    if old is not None and not busy:
        old.shutdown(wait=False)  # survey and offset jobs share the pool without counting as busy: let them finish


def _pool_executor():
    global _pool
    wanted = WORKERS or automatic_workers()
    if _pool is not None and _pool._max_workers != wanted and not _inflight:
        _pool.shutdown(wait=False)  # queued survey and offset jobs still finish
        _pool = None
    if _pool is None:
        workers = wanted
        _pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                    initializer=_init_worker)
        atexit.register(_pool.shutdown, wait=False, cancel_futures=True)
    return _pool


def _fit_bead(bead, need_ext, methods):
    """Worker side: run the requested fits with the bead's own code."""
    eom = {}
    for method in methods:
        try:
            bead.get_EoM_parameters(method)
            eom[method] = bead._EoMparams[method]
        except np.linalg.LinAlgError as error:
            eom[method] = {"error": str(error)}
    # the long pendulum fit computes the extension anyway: hand it back
    return (bead.get_extension() if need_ext or bead.lever() else None), eom, bead._eom_options


def _missing(bead, need_ext):
    ext = need_ext and (bead._extension is None or bead.outdated["ext"])
    stale = bead.outdated["eom"] or bead._eom_options != bead.eom_options()
    methods = tuple(m for m in FORCE_METHODS if stale or m not in bead._EoMparams)
    return ext, methods


def fill_caches(beads, need_ext=True, progress=None, cancelled=lambda: False):
    """Fit everything the given beads do not have yet, in parallel.

    beads: SingleBeadMeasurement objects (magnetic beads; one per plateau).
    progress(done, total) is called as fits finish; cancelled() is polled and
    stops the work early (fits already running finish and are discarded).
    A result is stored only if the bead's trace and settings are still the
    ones it was computed from (they change when offsets or settings change).
    """
    jobs = []
    for bead in beads:
        ext, methods = _missing(bead, need_ext)
        if ext or methods:
            jobs.append((bead, ext, methods))
    total = len(jobs)
    if progress:
        progress(0, total)
    if not jobs:
        return 0
    jobs.sort(key=lambda job: -job[0].trace.shape[1])  # longest first packs the workers best
    pool = _pool_executor()
    pending, keys = {}, {}
    with _inflight_lock:
        for bead, ext, methods in jobs:
            settings = (bead.fs, bead.ax, bead.radius, bead.kT, getattr(bead, "noise_prior", None), bead.lever())
            key = (id(bead), id(bead.trace), settings, ext, methods)
            entry = _inflight.get(key)
            if entry is None or entry[0].cancelled():
                future = pool.submit(_fit_bead, bead, ext, methods)
                entry = _inflight[key] = [future, 0]
                future.add_done_callback(lambda f, key=key: _forget(key, f))
            entry[1] += 1
            pending[entry[0]] = (bead, bead.trace, settings)
            keys[entry[0]] = key
    done = 0
    try:
        while pending:
            finished, _ = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            if cancelled():
                break
            for future in finished:
                bead, trace, settings = pending.pop(future)
                _release(keys[future], cancel=False)
                if future.cancelled():
                    continue
                ext, eom, eom_options = future.result()
                done += 1
                if (bead.fs, bead.ax, bead.radius, bead.kT, getattr(bead, "noise_prior", None),
                        bead.lever()) != settings:
                    continue
                if ext is not None and bead.trace is trace:
                    bead._extension = ext
                    bead.outdated["ext"] = False
                if eom and ((bead.ax != 2 and not bead.lever()) or bead.trace is trace):  # z feeds these fits
                    if bead._eom_options != eom_options:
                        bead._EoMparams.clear()
                        bead._force.clear()
                        bead._eom_options = eom_options
                    bead._EoMparams.update(eom)
                    bead.outdated["eom"] = False
            if progress and finished:
                progress(done, total)
    finally:
        for future in pending:  # cancel only what no other caller still waits for
            _release(keys[future], cancel=True)
    return done


def _forget(key, future):
    with _inflight_lock:
        if key in _inflight and _inflight[key][0] is future:
            del _inflight[key]


def _release(key, cancel):
    with _inflight_lock:
        entry = _inflight.get(key)
        if entry is None:
            return
        entry[1] -= 1
        if cancel and entry[1] <= 0:
            entry[0].cancel()
