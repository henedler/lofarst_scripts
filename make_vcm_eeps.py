#!/usr/bin/env python3
"""Export the common-mode (and optionally the differential-mode) embedded element
patterns of LOFAR LBA from the single-ended EEP simulations, in the same .mat
format as the differential-mode files, so lofstatcal's EEPInterpolator can load
them unchanged (point it at the output directory).

Input: the single-ended simulation files (e.g. LOFAR_LBA_EEP/CS002/
lba_CS002_single_ended_pat_freqNNmhz.mat) with
    Voc_se     (4 Nant, 2, theta, phi)  open-circuit voltage pattern of every arm (port),
                                        phase-referenced to the station centre
    Zant_se    (4 Nant, 4 Nant)         impedance matrix of all ports
    Zlna_se    (1, 1)                   single-ended LNA impedance
    Vdiff_pol1/2 (Nant, 2, theta, phi)  the differential-mode EEPs lofstatcal uses,
                                        phase-referenced to each element
Port order per antenna: [pol1 arm a, pol1 arm b, pol2 arm a, pol2 arm b].

Following Arts et al. (2021, IJAP 5598380, appendix), every port is terminated with
the single-ended LNA impedance:
    V = Z_L (Z + Z_L 1)^-1 V_oc
This fixes the LNA's common-mode input impedance to Z_c = Z_L / 2. With --zc-r/--zc-c
(e.g. from scan_cm_load.py) the common-mode load is set separately, keeping the
differential input impedance Z_d = 2 Z_L: each dipole's two inputs see
    Y = [[y_s + y_m, -y_m], [-y_m, y_s + y_m]],  y_s = 1/(2 Z_c),  y_m = 1/Z_d - y_s/2,
    V = (1 + Z Y_L)^-1 V_oc
Then the differential mode changes too (coupling between neighbours): export both modes
with the same --zc-* and use them together.
    v_diff,n = V_n,a - V_n,b              (differential mode; reproduces Vdiff_pol1/2)
    v_cm,n   = (V_n,a + V_n,b) / 2        (common mode)
and both are moved to the element phase reference with exp(-j k r_ant . u).

Output: one file per frequency with the same name in OUTDIR/<station>/, holding
Freq, Theta, Phi, Positions and the chosen mode in the variables Vdiff_pol1 and
Vdiff_pol2 (the names lofstatcal reads) plus Mode = 'common' or 'differential'.

The differential mode is recomputed only as a check (--mode differential exports it,
for a self-consistent set). The script reports per file how well the recomputed differential mode matches the
Vdiff_pol1/2 in the file, for the inner 24 antennas and the other 72 separately. For CS002
the inner 24 antennas (0-23) do NOT match: their recomputed patterns are up to ~8x too
strong (40 MHz). With --inner file (default), these antennas (and any other antenna whose
recomputed differential mode deviates by more than --bad-err from the file) keep the
file's Vdiff in --mode differential and get a zero common mode in --mode common.
--inner keep exports the recomputed patterns for all antennas, --inner zero only zeroes
their common mode.

Usage:
    make_vcm_eeps.py LOFAR_LBA_EEP/CS002 LOFAR_LBA_EEP_VCM [--mode common] [--inner file|keep|zero]
                     [--freqs 30-80] [--zc-r OHM --zc-c PF [--zc-topology series|parallel]]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
from scipy import io as sio

C_LIGHT = 299792458.0
N_INNER = 24


def load_admittance(n, zl, zc):
    """block-diagonal admittance of the LNA inputs, one 2x2 block per dipole (ports 2k, 2k+1)"""
    ys = 1.0 / (2.0 * zc)
    ym = 1.0 / (2.0 * zl) - ys / 2.0                                    # Z_d = 2 Z_L
    Y = np.zeros((n, n), dtype=complex)
    a = np.arange(0, n, 2)
    Y[a, a] = Y[a + 1, a + 1] = ys + ym
    Y[a, a + 1] = Y[a + 1, a] = -ym
    return Y


def z_common(freq_hz, r, c_pf, topology):
    yc = 1j * 2 * np.pi * freq_hz * c_pf * 1e-12
    return r + 1.0 / yc if topology == "series" else 1.0 / (1.0 / r + yc)


def process(path, mode, inner, zc_spec=None, bad_err=0.5, inner_ants=range(N_INNER)):
    m = sio.loadmat(path)
    voc = m["Voc_se"]
    z = m["Zant_se"]
    zl = complex(m["Zlna_se"].ravel()[0])
    nport = z.shape[0]
    nant = nport // 4
    if voc.shape[0] != nport or nport % 4:
        raise RuntimeError(f"{path}: unexpected Voc_se {voc.shape} / Zant_se {z.shape}")
    freq = float(m["Freq"].ravel()[0])
    theta = np.deg2rad(m["Theta"].ravel().astype(float))           # from zenith
    phi = np.deg2rad(m["Phi"].ravel().astype(float))
    pos = m["Positions"]                                             # (nant, 2) [m]

    # loaded port voltages
    if zc_spec is None:
        v = zl * np.linalg.solve(z + zl * np.eye(nport), voc.reshape(nport, -1))
    else:
        zc = z_common(freq, *zc_spec)
        v = np.linalg.solve(np.eye(nport) + z @ load_admittance(nport, zl, zc), voc.reshape(nport, -1))
    v = v.reshape(voc.shape)

    # station-centre -> element phase reference (as Vdiff_pol1/2)
    k = 2 * np.pi * freq / C_LIGHT
    ux = np.sin(theta)[:, None] * np.cos(phi)[None]
    uy = np.sin(theta)[:, None] * np.sin(phi)[None]
    geo = np.exp(-1j * k * (pos[:, 0, None, None] * ux + pos[:, 1, None, None] * uy))[:, None]

    diff = [(v[0::4] - v[1::4]) * geo, (v[2::4] - v[3::4]) * geo]
    cm = [(v[0::4] + v[1::4]) / 2 * geo, (v[2::4] + v[3::4]) / 2 * geo]

    # check against the differential-mode file content
    err = []
    for p, d in enumerate(diff):
        ref = m[f"Vdiff_pol{p + 1}"]
        e = np.linalg.norm((d - ref).reshape(nant, -1), axis=1) / np.linalg.norm(ref.reshape(nant, -1), axis=1)
        err.append(e)
    err = np.max(err, axis=0)                                        # worse of the two pols, per antenna

    out = cm if mode == "common" else diff
    bad = np.zeros(nant, bool)
    bad[list(inner_ants)] = True
    if zc_spec is None:
        bad |= err > bad_err
    else:                                                               # judge with the simulation's own load
        v0 = (zl * np.linalg.solve(z + zl * np.eye(nport), voc.reshape(nport, -1))).reshape(voc.shape)
        e0 = []
        for p, (a, b) in enumerate(((0, 1), (2, 3))):
            ref = m[f"Vdiff_pol{p + 1}"]
            d0 = (v0[a::4] - v0[b::4]) * geo
            e0.append(np.linalg.norm((d0 - ref).reshape(nant, -1), axis=1) / np.linalg.norm(ref.reshape(nant, -1), axis=1))
        bad |= np.max(e0, axis=0) > bad_err
    if inner == "file":
        for p, o in enumerate(out):
            o[bad] = m[f"Vdiff_pol{p + 1}"][bad] if mode == "differential" else 0.0
    elif inner == "zero" and mode == "common":
        for o in out:
            o[bad] = 0.0
    res = {
        "Freq": m["Freq"], "Theta": m["Theta"], "Phi": m["Phi"], "Positions": m["Positions"],
        "Vdiff_pol1": out[0].astype(np.complex64), "Vdiff_pol2": out[1].astype(np.complex64),
        "Mode": mode,
        "Zc_load": "Zlna_se/2 (as simulated)" if zc_spec is None else
                   f"{zc_spec[2]} R={zc_spec[0]} Ohm C={zc_spec[1]} pF, Zd = 2 Zlna_se",
        "Vdiff_check_relerr": err,
        "replaced_antennas": np.where(bad)[0] if inner != "keep" else np.zeros(0, int),
    }
    p_cm = np.median([np.sum(np.abs(c[a]) ** 2) / np.sum(np.abs(d[a]) ** 2)
                      for c, d in zip(cm, diff) for a in range(N_INNER, nant)])
    return res, freq, err, p_cm, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("indir", help="directory with the single-ended .mat files (e.g. LOFAR_LBA_EEP/CS002)")
    ap.add_argument("outdir", help="output EEP directory; files go to OUTDIR/<station>/")
    ap.add_argument("--mode", choices=["common", "differential"], default="common")
    ap.add_argument("--inner", choices=["file", "keep", "zero"], default="file",
                    help="antennas whose recomputed differential mode does not match the file (CS002: 0-23): "
                         "file (default): file's Vdiff in --mode differential, zero common mode; keep: recomputed "
                         "patterns; zero: zero common mode only")
    ap.add_argument("--inner-antennas", default="0-23", help="antennas always treated as not matching (default 0-23)")
    ap.add_argument("--bad-err", type=float, default=0.5,
                    help="also treat antennas whose recomputed vdiff deviates by more than this (relative) as not matching")
    ap.add_argument("--freqs", default=None, help="only this range in MHz, e.g. 30-80")
    ap.add_argument("--zc-r", type=float, default=None, help="common-mode load resistance (Ohm)")
    ap.add_argument("--zc-c", type=float, default=None, help="common-mode load capacitance (pF)")
    ap.add_argument("--zc-topology", choices=["series", "parallel"], default="series")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if (args.zc_r is None) != (args.zc_c is None):
        sys.exit("give both --zc-r and --zc-c")
    zc_spec = None if args.zc_r is None else (args.zc_r, args.zc_c, args.zc_topology)
    inner_ants = []
    for part in args.inner_antennas.split(","):
        if part.strip():
            lo_, _, hi_ = part.partition("-")
            inner_ants += list(range(int(lo_), int(hi_ or lo_) + 1))

    files = sorted(glob.glob(os.path.join(args.indir, "*.mat")),
                   key=lambda s: int(re.search(r"freq(\d+)", s).group(1)) if re.search(r"freq(\d+)", s) else 0)
    if args.freqs:
        lo, hi = (float(x) for x in args.freqs.split("-"))
        files = [f for f in files if lo <= int(re.search(r"freq(\d+)", f).group(1)) <= hi]
    if not files:
        sys.exit(f"no .mat files in {args.indir}")
    station = re.search(r"_([A-Z]{2}\d{3})_", os.path.basename(files[0])).group(1)
    outdir = os.path.join(args.outdir, station)
    os.makedirs(outdir, exist_ok=True)
    print(f"{len(files)} files, station {station}, mode {args.mode}, inner antennas: {args.inner}, common-mode load: "
          + ("Zlna_se/2 (as simulated)" if zc_spec is None else
             f"{args.zc_topology} {args.zc_r} Ohm, {args.zc_c} pF") + f" -> {outdir}")
    if zc_spec is not None:
        print("  (the vdiff check below then compares with the file's Vdiff made with the simulated load)")
    print(f"{'freq':>6} {'vdiff check (rel. err.)':>34} {'P_cm/P_diff':>12}")
    print(f"{'MHz':>6} {'outer median':>14} {'outer max':>10} {'inner med':>10} {'(outer)':>12}")
    for path in files:
        target = os.path.join(outdir, os.path.basename(path))
        if os.path.exists(target) and not args.overwrite:
            print(f"  exists, skipped: {target}")
            continue
        res, freq, err, p_cm, bad = process(path, args.mode, args.inner, zc_spec, args.bad_err, inner_ants)
        sio.savemat(target, res, do_compression=False)
        print(f"{freq / 1e6:6.1f} {np.median(err[N_INNER:]):14.3f} {np.max(err[N_INNER:]):10.3f} "
              f"{np.median(err[:N_INNER]):10.3f} {p_cm:12.4f}"
              + (f"   replaced: {bad.sum()} antennas" if args.inner != "keep" else ""), flush=True)
    print("done. lofstatcal: EEPInterpolator(path_to_eeps=OUTDIR, station=...) "
          "or predict_lfsm_ms.py --cm-eep-dir OUTDIR")


if __name__ == "__main__":
    main()
