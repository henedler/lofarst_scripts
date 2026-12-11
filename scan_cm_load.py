#!/usr/bin/env python3
"""Scan the common-mode input impedance Z_c of the LBA LNA and compare the resulting
simulated common-mode resonance with the resonance seen in the data.

The single-ended EEP simulation (LOFAR_LBA_EEP/<station>/*single_ended*.mat) loads every
arm with Z_LNA (Zlna_se) to ground. That fixes the LNA's differential input impedance to
Z_d = 2 Z_LNA and its common-mode input impedance to Z_c = Z_LNA / 2. Here Z_d is kept
(from the file, per frequency) and Z_c is free. For a symmetric LNA the two inputs of a
dipole see the admittance matrix
    Y = [[y_s + y_m, -y_m], [-y_m, y_s + y_m]],   y_s = 1 / (2 Z_c),   y_m = 1 / Z_d - y_s / 2
(y_s: each input to ground, y_m: between the inputs) and the loaded arm voltages are
    V = (1 + Z Y_L)^-1 V_oc            (Y_L block-diagonal, one 2x2 block per dipole)
which for Z_c = Z_LNA / 2 is the simulation's own V = Z_LNA (Z + Z_LNA)^-1 V_oc.
Z_c is modelled as R_c in series (default) or in parallel with C_c.

Per frequency, load and antenna the script computes the sky-averaged (sin(theta) weighted)
powers of the differential mode v_d = V_a - V_b and of the common mode v_c = (V_a + V_b)/2,
and the amplitude ratio r = sqrt(P_cm / P_diff) (median over the chosen antennas). The
curve r(nu) is then compared with the data resonance, an amplitude Lorentzian
    L(nu) = 1 / sqrt(1 + ((nu - nu0) / (Gamma/2))^2)      (defaults nu0 = 62.06, Gamma = 2.5 MHz)
by a linear fit r = alpha L + quadratic background; 'mismatch' = rms(residual) / alpha (0 = same shape).
With --data-fit, nu0 and Gamma are the medians of your RESONANCE fits (the pole of the resonance).
A free Lorentzian fit to r(nu) gives the simulated nu0 and Gamma for every load.

The simulation is sampled every 1 MHz, too coarse for a resonance a few MHz (or less) wide.
But the resonance only appears in the matrix inverse (1 + Z Y_L)^-1: Z, Z_LNA and the
sky-averaged V_oc Gram matrices vary smoothly with frequency. They are therefore
interpolated with cubic splines to a fine frequency grid (--step, default 0.1 MHz), and the
resonance is computed there. --validate checks this by leaving out every interior sample in
turn and comparing the interpolated r with the computed one (simulation load).

The first pass over the .mat files stores small per-frequency summaries (impedance matrix,
LNA impedance and the weighted V_oc Gram matrix per zenith-angle band) in --cache, so a
second scan with other grids takes minutes. Needs the files at 1 MHz steps over the fit
range (e.g. 50-75 MHz).

Outputs (in --outdir): scan_cm_load.txt (all loads, best first; the simulation's own load
marked 'sim'), scan_cm_load.npz, scan_cm_load.png (mismatch, nu0, Gamma over the grid and
the resonance curves of the simulation's load, the best load and the data).

The best Z_c can then be used to export a consistent pair of EEP sets:
    make_vcm_eeps.py IN OUT_VCM  --mode common       --zc-r R --zc-c C
    make_vcm_eeps.py IN OUT_DIFF --mode differential --zc-r R --zc-c C

Usage:
    scan_cm_load.py LOFAR_LBA_EEP/CS002 [--freqs 50-75] [--fit-range 57-68] [--data-fit resonance_fit_basic.txt]
                    [--r-grid 0.5,500,25] [--c-grid 5,300,25] [--topology series]
                    [--nu0 62.06] [--gamma 2.5] [--antennas 24-95] [--band 0-85]
                    [--step 0.1] [--nproc 8] [--validate] [--cache scan_cache] [--outdir scan_cm]
"""
import os

# one BLAS/OpenMP thread per process: parallelism comes from --nproc. Without this every worker starts
# as many BLAS threads as the node has cores, and --nproc workers exceed the per-user process limit
# ("fork: Resource temporarily unavailable"). Set the variables yourself to override.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import glob
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import io as sio
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit

BANDS = [(0.0, 85.0), (0.0, 30.0), (30.0, 60.0), (60.0, 85.0)]        # zenith angle (deg); 85 = 5 deg elevation


def freq_of(path):
    return int(re.search(r"freq(\d+)", path).group(1))


def parse_range(s, n):
    out = []
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return np.array([x for x in out if 0 <= x < n])


def grid(spec):
    lo, hi, n = spec.split(",")
    return np.geomspace(float(lo), float(hi), int(n))


# ---------------------------------------------------------------- per-frequency summaries
def summary(path, cache_dir):
    """Z, Z_LNA and the sin(theta)-weighted Gram matrices sum_dir w V_oc V_oc^H per zenith band"""
    cache = os.path.join(cache_dir, os.path.basename(path).replace(".mat", "_gram.npz"))
    if os.path.exists(cache):
        d = np.load(cache)
        if [tuple(b) for b in d["bands"]] == BANDS:
            return float(d["freq"]), d["Z"], complex(d["zl"]), d["grams"]
    m = sio.loadmat(path, variable_names=["Voc_se", "Zant_se", "Zlna_se", "Freq", "Theta", "Phi"])
    voc = m["Voc_se"]
    n = voc.shape[0]
    th = m["Theta"].ravel().astype(float)
    ph = m["Phi"].ravel().astype(float)
    ph_ok = ph < 360.0 - 1e-6                                          # 0 and 360 are the same direction
    grams = []
    for lo, hi in BANDS:
        st = (th >= lo) & (th <= hi)
        w = np.sqrt(np.sin(np.deg2rad(th[st])))
        x = voc[:, :, st][:, :, :, ph_ok] * w[None, None, :, None]
        x = x.reshape(n, -1)
        grams.append(x @ x.conj().T)
    grams = np.array(grams)
    f = float(m["Freq"].ravel()[0])
    zl = complex(m["Zlna_se"].ravel()[0])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cache, freq=f, Z=m["Zant_se"], zl=zl, grams=grams, bands=np.array(BANDS))
    return f, m["Zant_se"], zl, grams


# ---------------------------------------------------------------- loads
def z_common(freq_hz, r, c_pf, topology):
    w = 2 * np.pi * freq_hz
    yc = 1j * w * c_pf * 1e-12
    return r + 1.0 / yc if topology == "series" else 1.0 / (1.0 / r + yc)


def load_admittance(n, zl, zc):
    """block-diagonal Y_L for pairs of ports (2k, 2k+1) = the two arms of one dipole; zc None: simulation load"""
    if zc is None:
        return np.eye(n) / zl
    ys = 1.0 / (2.0 * zc)
    ym = 1.0 / (2.0 * zl) - ys / 2.0                                    # Z_d = 2 Z_LNA
    Y = np.zeros((n, n), dtype=complex)
    a = np.arange(0, n, 2)
    b = a + 1
    Y[a, a] = Y[b, b] = ys + ym
    Y[a, b] = Y[b, a] = -ym
    return Y


def mode_powers(Z, Y, grams, receptors):
    """P_diff, P_cm (nband, nreceptor) for the loaded array"""
    n = Z.shape[0]
    a = np.arange(0, n, 2)
    ZY = np.empty_like(Z, dtype=complex)                                # Z @ Y for block-diagonal Y, O(n^2)
    ZY[:, a] = Z[:, a] * Y[a, a] + Z[:, a + 1] * Y[a + 1, a]
    ZY[:, a + 1] = Z[:, a] * Y[a, a + 1] + Z[:, a + 1] * Y[a + 1, a + 1]
    T = np.linalg.inv(np.eye(n) + ZY)                                   # V = T V_oc
    D = (T[0::2] - T[1::2])[receptors]                                  # rows: receptor 2*ant + pol
    C = ((T[0::2] + T[1::2]) / 2)[receptors]
    pd = np.array([((D @ g) * D.conj()).sum(axis=1).real for g in grams])
    pc = np.array([((C @ g) * C.conj()).sum(axis=1).real for g in grams])
    return pd, pc


# ---------------------------------------------------------------- frequency interpolation
_G = {}                                                                 # shared with forked workers


def setup_interp(fmhz, Zs, zls, grams, iband):
    _G["Z"] = CubicSpline(fmhz, np.array(Zs), axis=0)
    _G["G"] = CubicSpline(fmhz, np.array([g[iband] for g in grams])[:, None], axis=0)
    _G["zl"] = (fmhz, np.array(zls))                                      # Z_LNA: linear (a linear table)


def at_freq(nu):
    fz, zz = _G["zl"]
    zl = np.interp(nu, fz, zz.real) + 1j * np.interp(nu, fz, zz.imag)
    return _G["Z"](nu), zl, _G["G"](nu)


def eval_freq(job):
    """r for the simulation load and for every grid load at one (fine) frequency"""
    nu, R, Cg, topology, receptors = job
    Z, zl, g = at_freq(nu)
    n = Z.shape[0]
    pd, pc = mode_powers(Z, load_admittance(n, zl, None), g, receptors)
    r_sim = float(np.median(np.sqrt(pc[0] / pd[0])))
    out = np.empty((len(R), len(Cg)))
    for i, r in enumerate(R):
        for j, c in enumerate(Cg):
            pd, pc = mode_powers(Z, load_admittance(n, zl, z_common(nu * 1e6, r, c, topology)), g, receptors)
            out[i, j] = np.median(np.sqrt(pc[0] / pd[0]))
    return r_sim, out


def validate(fmhz, Zs, zls, grams, iband, receptors):
    """leave-one-out: r (simulation load) computed at a sample vs interpolated from the others"""
    print("validation of the frequency interpolation (simulation load, leave one out):")
    print(f"  {'MHz':>6} {'computed':>9} {'interpolated':>12}")
    for k in range(1, len(fmhz) - 1):
        keep = np.arange(len(fmhz)) != k
        setup_interp(fmhz[keep], [Zs[i] for i in np.where(keep)[0]], [zls[i] for i in np.where(keep)[0]],
                     [grams[i] for i in np.where(keep)[0]], iband)
        Z, zl, g = at_freq(fmhz[k])
        pd, pc = mode_powers(Z, load_admittance(Z.shape[0], zl, None), g, receptors)
        r_int = np.median(np.sqrt(pc[0] / pd[0]))
        pd, pc = mode_powers(Zs[k], load_admittance(Z.shape[0], zls[k], None), grams[k][iband][None], receptors)
        print(f"  {fmhz[k]:6.1f} {np.median(np.sqrt(pc[0] / pd[0])):9.3f} {r_int:12.3f}")


# ---------------------------------------------------------------- shape comparison
def lorentz_amp(nu, nu0, gamma):
    return 1.0 / np.sqrt(1.0 + ((nu - nu0) / (gamma / 2.0)) ** 2)


def data_pole(path):
    """median nu0 and Gamma of the resonance from a RESONANCE fit file (resonance_fit_basic.txt / _advanced.txt):
    the pole of the data resonance. With several resonances per fit, the one with the largest median A in
    55-70 MHz. (The magnitude |kappa| itself is not compared: its Fano shape comes from interference with
    the non-resonant leakage, which the phase-free power ratio of the simulation cannot show.)"""
    names = None
    rows = []
    for line in open(path):
        if line.startswith("#"):
            if "nu0_MHz" in line:
                names = line.lstrip("#").split()
            continue
        if line.strip():
            rows.append(line.split())
    if names is None:
        sys.exit(f"{path}: no column header with nu0_MHz")
    col = {nm: i for i, nm in enumerate(names)}
    ok = [r for r in rows if r[col["status"]] == "ok"]
    nres = len([nm for nm in names if nm.startswith("nu0_MHz_")])
    best = None
    for j in range(1, nres + 1):
        nu0 = np.array([float(r[col[f"nu0_MHz_{j}"]]) for r in ok])
        gam = np.array([float(r[col[f"Gamma_MHz_{j}"]]) for r in ok])
        amp = np.array([float(r[col[f"A_{j}"]]) for r in ok])
        if not 55 <= np.median(nu0) <= 70:
            continue
        if best is None or np.median(amp) > best[2]:
            best = (float(np.median(nu0)), float(np.median(gam)), float(np.median(amp)), len(ok))
    if best is None:
        sys.exit(f"{path}: no resonance between 55 and 70 MHz")
    print(f"data resonance from {path}: median of {best[3]} fits: nu0 {best[0]:.2f} MHz, Gamma {best[1]:.2f} MHz, "
          f"A {best[2]:.3f}")
    return best[0], best[1]


def compare(nu, r, L):
    """r ~ alpha L + quadratic background in (nu - mean nu) (least squares): the simulated ratio has a curved
    non-resonant level. Returns alpha, background coefficients, mismatch = rms(res)/alpha"""
    x = nu - nu.mean()
    A = np.vstack([L, np.ones_like(L), x, x ** 2]).T
    p, *_ = np.linalg.lstsq(A, r, rcond=None)
    alpha, bb = p[0], p[1:]
    if alpha <= 0:
        return alpha, bb, np.inf
    res = r - A @ p
    return alpha, bb, float(np.sqrt(np.mean(res ** 2)) / alpha)


def background(nu, bb):
    x = nu - nu.mean()
    return bb[0] + bb[1] * x + bb[2] * x ** 2


def fit_lorentz(nu, r):
    """free Lorentzian (amplitude shape) on a quadratic background: nu0, Gamma"""
    i = int(np.argmax(r))
    m = nu.mean()
    p0 = [nu[i], 2.0, r[i] - np.min(r), np.min(r), 0.0, 0.0]
    try:
        p, _ = curve_fit(lambda f, x0, g, a, b, c, q: a * lorentz_amp(f, x0, g) + b + c * (f - m) + q * (f - m) ** 2,
                         nu, r, p0=p0, bounds=([nu.min(), 0.1, 0, -np.inf, -np.inf, -np.inf],
                                               [nu.max(), 15, np.inf, np.inf, np.inf, np.inf]), maxfev=20000)
        return p[0], p[1]
    except Exception:
        return np.nan, np.nan


# ---------------------------------------------------------------- plot
def plot(path, R, Cg, mis, nu0s, gams, nu, curves, labels, data_nu0, data_gamma, topology, L, data_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    ext = dict(shading="nearest")
    for a, val, title, cmap, vlim in (
            (ax[0, 0], np.log10(mis), "log10 shape mismatch (0 = data shape)", "viridis_r", None),
            (ax[0, 1], nu0s, "simulated nu0 (MHz)", "RdBu_r", (data_nu0 - 3, data_nu0 + 3)),
            (ax[1, 0], gams, "simulated Gamma (MHz)", "magma", (0, 3 * data_gamma))):
        kw = {} if vlim is None else {"vmin": vlim[0], "vmax": vlim[1]}
        im = a.pcolormesh(Cg, R, val, cmap=cmap, **ext, **kw)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("C_c (pF)")
        a.set_ylabel("R_c (Ohm)")
        a.set_title(title + f"  [{topology} R-C]", loc="left", fontsize=9)
        fig.colorbar(im, ax=a)
        ib = np.unravel_index(np.nanargmin(mis), mis.shape)
        a.plot(Cg[ib[1]], R[ib[0]], "w*", ms=12, mec="k")
    if np.isfinite(nu0s).any():
        ax[0, 1].contour(Cg, R, nu0s, levels=[data_nu0], colors="k", linewidths=1)
        ax[1, 0].contour(Cg, R, gams, levels=[data_gamma], colors="w", linewidths=1)
    a = ax[1, 1]
    a.plot(nu, L, color="#666666", lw=2.5, label=data_label)
    for (r, (alpha, bb)), lab, col in zip(curves, labels, ("#f47230", "#257de0")):
        a.plot(nu, (r - background(nu, bb)) / alpha, "-", lw=1.5, color=col, label=lab)
    a.set_xlabel("Frequency (MHz)")
    a.set_ylabel("normalised resonance; simulation: (r - background) / alpha")
    a.set_title("resonance shape", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=8)
    a.grid(color="#e5e5e5", lw=0.8)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("indir", help="directory with the single-ended .mat files (e.g. LOFAR_LBA_EEP/CS002)")
    ap.add_argument("--freqs", default="50-75", help="files to use (MHz range)")
    ap.add_argument("--fit-range", default="57-68", help="frequency range (MHz) for the shape comparison")
    ap.add_argument("--r-grid", default="0.5,500,25", help="R_c grid: min,max,n (Ohm, log-spaced)")
    ap.add_argument("--c-grid", default="5,300,25", help="C_c grid: min,max,n (pF, log-spaced)")
    ap.add_argument("--topology", choices=["series", "parallel"], default="series",
                    help="R_c and C_c in series (default) or in parallel")
    ap.add_argument("--nu0", type=float, default=62.06, help="data resonance frequency (MHz)")
    ap.add_argument("--gamma", type=float, default=2.5, help="data resonance width Gamma (MHz)")
    ap.add_argument("--data-fit", default=None,
                    help="RESONANCE fit file (e.g. resonance_fit_basic.txt): take nu0 and Gamma of the data "
                         "resonance (its pole) as the median of the fits instead of --nu0/--gamma")
    ap.add_argument("--antennas", default="24-95", help="antennas for the median (default: outer 72 of CS002)")
    ap.add_argument("--band", default="0-85", choices=[f"{int(a)}-{int(b)}" for a, b in BANDS],
                    help="zenith-angle band for the sky average (deg)")
    ap.add_argument("--step", type=float, default=0.1, help="fine frequency step (MHz)")
    ap.add_argument("--nproc", type=int, default=1, help="processes (one frequency each)")
    ap.add_argument("--validate", action="store_true", help="leave-one-out check of the frequency interpolation")
    ap.add_argument("--cache", default="scan_cache")
    ap.add_argument("--outdir", default="scan_cm")
    args = ap.parse_args()
    if args.data_fit:
        args.nu0, args.gamma = data_pole(args.data_fit)

    lo, hi = (float(x) for x in args.freqs.split("-"))
    files = sorted((p for p in glob.glob(os.path.join(args.indir, "*.mat")) if re.search(r"freq\d+", p)
                    and lo <= freq_of(p) <= hi), key=freq_of)
    if len(files) < 5:
        sys.exit(f"need the .mat files at 1 MHz steps in {args.freqs} MHz; found {len(files)}")
    fmhz = np.array([freq_of(p) for p in files], dtype=float)
    if np.any(np.diff(fmhz) > 1.0):
        print(f"WARNING: frequency gaps in {fmhz.tolist()} - the resonance is only ~2.5 MHz wide")
    flo, fhi = (float(x) for x in args.fit_range.split("-"))
    fit = (fmhz >= flo) & (fmhz <= fhi)
    iband = [f"{int(a)}-{int(b)}" for a, b in BANDS].index(args.band)
    R, Cg = grid(args.r_grid), grid(args.c_grid)
    os.makedirs(args.outdir, exist_ok=True)

    print(f"{len(files)} files {fmhz.min():.0f}-{fmhz.max():.0f} MHz; grid {len(R)} R_c x {len(Cg)} C_c "
          f"({args.topology}); data nu0 {args.nu0}, Gamma {args.gamma} MHz; fit {args.fit_range} MHz; "
          f"band {args.band} deg from zenith")
    Zs, zls, grams = [], [], []
    t0 = time.time()
    for path in files:
        f, Z, zl, g = summary(path, args.cache)
        Zs.append(Z)
        zls.append(zl)
        grams.append(g)
        print(f"  {f / 1e6:5.1f} MHz  Z_LNA {zl.real:6.2f}{zl.imag:+8.2f}j  ({time.time() - t0:.0f} s)", flush=True)
    n = Zs[0].shape[0]
    receptors = np.concatenate([2 * a + np.array([0, 1]) for a in parse_range(args.antennas, n // 4)])
    if args.validate:
        validate(fmhz, Zs, zls, grams, iband, receptors)
    setup_interp(fmhz, Zs, zls, grams, iband)
    nu = np.arange(max(flo, fmhz.min()), min(fhi, fmhz.max()) + 1e-9, args.step)
    jobs = [(x, R, Cg, args.topology, receptors) for x in nu]
    print(f"computing {len(nu)} frequencies x {len(R) * len(Cg)} loads with {args.nproc} processes ...", flush=True)
    if args.nproc > 1:
        with Pool(args.nproc) as pool:
            res = pool.map(eval_freq, jobs, chunksize=1)
    else:
        res = [eval_freq(j) for j in jobs]
    ratio_sim = np.array([r[0] for r in res])                           # (nnu,)
    ratio = np.moveaxis(np.array([r[1] for r in res]), 0, -1)           # (nR, nC, nnu)
    print(f"  done ({time.time() - t0:.0f} s)")

    L = lorentz_amp(nu, args.nu0, args.gamma)
    mis = np.full((len(R), len(Cg)), np.inf)
    nu0s = np.full_like(mis, np.nan)
    gams = np.full_like(mis, np.nan)
    ab = np.zeros((len(R), len(Cg), 3))
    for i in range(len(R)):
        for j in range(len(Cg)):
            r = ratio[i, j]
            alpha, bb, mis[i, j] = compare(nu, r, L)
            ab[i, j] = alpha, bb[0], bb[1]
            nu0s[i, j], gams[i, j] = fit_lorentz(nu, r)
    a_s, b_s, mis_s = compare(nu, ratio_sim, L)
    nu0_s, g_s = fit_lorentz(nu, ratio_sim)

    # the simulation's own load as R-C (at the middle of the fit range)
    zl_mid = at_freq(args.nu0)[1] / 2
    w0 = 2 * np.pi * args.nu0 * 1e6
    if args.topology == "series":
        r_sim, c_sim = zl_mid.real, -1 / (w0 * zl_mid.imag) * 1e12
    else:
        y = 1 / zl_mid
        r_sim, c_sim = 1 / y.real, y.imag / w0 * 1e12

    order = np.dstack(np.unravel_index(np.argsort(mis, axis=None), mis.shape))[0]
    with open(os.path.join(args.outdir, "scan_cm_load.txt"), "w") as fh:
        fh.write(f"# scan_cm_load.py {args.indir}: {args.topology} R_c-C_c common-mode load, Z_d = 2 Z_LNA from the "
                 f"files; data nu0 {args.nu0} MHz, Gamma {args.gamma} MHz; fit {args.fit_range} MHz; band {args.band} deg; "
                 f"antennas {args.antennas}\n")
        fh.write("# r = sqrt(P_cm/P_diff) (median over antennas); r ~ alpha L_data + quadratic background (bg: its level at mid-range); mismatch = rms(res)/alpha; "
                 "nu0_sim, Gamma_sim from a free Lorentzian fit; r_peak = max r in the fit range\n")
        fh.write(f"# {'R_c_Ohm':>9} {'C_c_pF':>8} {'mismatch':>9} {'nu0_sim':>8} {'Gam_sim':>8} {'alpha':>7} "
                 f"{'bg':>7} {'r_peak':>7}\n")
        fh.write(f"  {r_sim:9.2f} {c_sim:8.1f} {mis_s:9.4f} {nu0_s:8.2f} {g_s:8.2f} {a_s:7.3f} {b_s[0]:7.3f} "
                 f"{np.max(ratio_sim):7.3f}   sim (Z_c = Z_LNA/2, as in the files)\n")
        for i, j in order:
            fh.write(f"  {R[i]:9.2f} {Cg[j]:8.1f} {mis[i, j]:9.4f} {nu0s[i, j]:8.2f} {gams[i, j]:8.2f} "
                     f"{ab[i, j, 0]:7.3f} {ab[i, j, 1]:7.3f} {np.max(ratio[i, j]):7.3f}\n")
    np.savez(os.path.join(args.outdir, "scan_cm_load.npz"), freq_MHz=nu, sample_freq_MHz=fmhz, R=R, C_pF=Cg, ratio=ratio,
             ratio_sim=ratio_sim, bands=np.array(BANDS), mismatch=mis, nu0_sim=nu0s, gamma_sim=gams,
             topology=args.topology, data_nu0=args.nu0, data_gamma=args.gamma)
    ib = tuple(order[0])
    print(f"simulation's load (Z_c = Z_LNA/2 ~ {r_sim:.1f} Ohm, {c_sim:.0f} pF {args.topology}): "
          f"mismatch {mis_s:.3f}, nu0 {nu0_s:.2f}, Gamma {g_s:.2f} MHz")
    print(f"best: R_c {R[ib[0]]:.2f} Ohm, C_c {Cg[ib[1]]:.1f} pF: mismatch {mis[ib]:.3f}, "
          f"nu0 {nu0s[ib]:.2f}, Gamma {gams[ib]:.2f} MHz, r_peak {np.max(ratio[ib]):.3f}")
    plot(os.path.join(args.outdir, "scan_cm_load.png"), R, Cg, mis, nu0s, gams, nu,
         [(ratio_sim, (a_s, b_s)), (ratio[ib], (ab[ib][0], ab[ib][1:]))],
         [f"simulation load (mismatch {mis_s:.2f})",
          f"best: {R[ib[0]]:.1f} Ohm, {Cg[ib[1]]:.0f} pF (mismatch {mis[ib]:.2f})"],
         args.nu0, args.gamma, args.topology, L,
         f"data: nu0 {args.nu0:.2f}, Gamma {args.gamma:.2f} MHz")
    print(f"wrote {args.outdir}/scan_cm_load.txt, .npz, .png")


if __name__ == "__main__":
    main()
