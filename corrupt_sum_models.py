#!/usr/bin/env python3
"""Corrupt several model columns with their DDECal direction solutions and sum them.

    OUT_pq = sum_d  G_p^d  M_pq^d  (G_q^d)^H

with G^d the solutions of direction d from a multi-direction DDECal h5parm
(scalar or diagonal). By default only the amplitudes are used (phases set to
zero), so that a following solve (e.g. a delay solve on DATA against OUT) still
has to find the instrumental phases itself; --with-phases also applies the
phases.

Example (after DDECal with modeldatacolumns=[MODEL_DATA_SUM,MODEL_RFI]):
    corrupt_sum_models.py L2086797_PL610LBA_XST.MS --h5parm rfi_dd.h5 \
        --columns MODEL_DATA_SUM MODEL_RFI --out-column MODEL_AMPSUM
then solve DATA against MODEL_AMPSUM (ddecal.modeldatacolumns=[MODEL_AMPSUM]).

Direction d is matched to column name C by the DDECal name "[C]" (or, failing
that, the direction name containing C). Unsolved entries (weight 0 or NaN) get
amplitude 1 (or 0 with --unsolved zero); antennas missing from the h5parm get 1.
"""
import argparse
import sys

import numpy as np
import casacore.tables as ct
import h5py


def read_soltab(h5, name):
    """val[time, freq, ant, dir, pol] (NaN where weight 0), time, freq, ants, dirs."""
    with h5py.File(h5, "r") as f:
        ss = f[list(f.keys())[0]]
        if name not in ss:
            return None
        g = ss[name]
        axes = g["val"].attrs["AXES"]
        axes = (axes.decode() if isinstance(axes, bytes) else str(axes)).split(",")
        val, wgt = g["val"][()], g["weight"][()]
        dec = lambda a: [x.decode() if isinstance(x, bytes) else str(x) for x in a]
        dirs = dec(g["dir"][()]) if "dir" in g else ["[]"]
        ants = dec(g["ant"][()])
        tim = g["time"][()]
        frq = g["freq"][()] if "freq" in g else np.array([0.0])
    for ax in ("freq", "dir", "pol"):
        if ax not in axes:
            val, wgt = val[..., None], wgt[..., None]
            axes.append(ax)
    order = [axes.index(a) for a in ("time", "freq", "ant", "dir", "pol")]
    val = np.transpose(val, order)
    wgt = np.transpose(wgt, order)
    return np.where(wgt > 0, val, np.nan), tim, frq, ants, dirs


def match_dir(dirs, col):
    for i, d in enumerate(dirs):
        if d == f"[{col}]":
            return i
    hits = [i for i, d in enumerate(dirs) if col in d]
    if len(hits) == 1:
        return hits[0]
    sys.exit(f"cannot match column {col} to one of the directions {dirs}")


def add_column(t, name, like="DATA"):
    if name in t.colnames():
        return
    desc = t.getcoldesc(like)
    desc["name"] = name
    dm = t.getdminfo(like)
    dm["NAME"] = name + "_dm"
    t.addcols(ct.maketabdesc(ct.makecoldesc(name, desc)), dm)
    print(f"added column {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms")
    ap.add_argument("--h5parm", required=True)
    ap.add_argument("--columns", nargs="+", default=["MODEL_DATA_SUM", "MODEL_RFI"])
    ap.add_argument("--out-column", default="MODEL_AMPSUM")
    ap.add_argument("--with-phases", action="store_true", help="also apply the phase solutions")
    ap.add_argument("--unsolved", choices=["one", "zero"], default="one",
                    help="gain for unsolved entries (default 1)")
    args = ap.parse_args()

    amp = read_soltab(args.h5parm, "amplitude000")
    if amp is None:
        sys.exit("no amplitude000 soltab in the h5parm (phase-only solve?)")
    G, tim, frq, ants, dirs = amp
    if args.with_phases:
        ph = read_soltab(args.h5parm, "phase000")
        if ph is None:
            sys.exit("--with-phases: no phase000 soltab")
        G = G * np.exp(1j * ph[0])
    else:
        G = G.astype(complex)
    fill = 1.0 if args.unsolved == "one" else 0.0
    nbad = int((~np.isfinite(G)).sum())
    G = np.where(np.isfinite(G), G, fill)
    npol = G.shape[-1]
    if npol not in (1, 2):
        sys.exit(f"{npol} polarisations: only scalar or diagonal solutions are supported")
    idir = [match_dir(dirs, c) for c in args.columns]
    print(f"h5parm directions {dirs}")
    for c, i in zip(args.columns, idir):
        a = np.abs(G[..., i, :])
        print(f"  {c:>16s} <- {dirs[i]}: |g| median {np.median(a):.3g}, 5-95% {np.percentile(a, 5):.3g}-{np.percentile(a, 95):.3g}")
    print(f"  {nbad} unsolved entries set to {fill}; phases {'applied' if args.with_phases else 'NOT applied'}")

    t_ant = ct.table(args.ms + "/ANTENNA", ack=False)
    names = list(t_ant.getcol("NAME"))
    t_ant.close()
    t_spw = ct.table(args.ms + "/SPECTRAL_WINDOW", ack=False)
    freq = t_spw.getcol("CHAN_FREQ")[0]
    t_spw.close()
    # antenna and channel mapping
    G_ms = np.ones(G.shape[:2] + (len(names),) + G.shape[3:], complex)
    missing = [n for n in names if n not in ants]
    for k, n in enumerate(names):
        if n in ants:
            G_ms[:, :, k] = G[:, :, ants.index(n)]
    if missing:
        print(f"  antennas not in h5parm (gain 1): {missing}")
    fidx = np.abs(freq[:, None] - frq[None]).argmin(1)              # (nchan,)
    pa = [0, 0, 1, 1] if npol == 2 else [0, 0, 0, 0]
    pb = [0, 1, 0, 1] if npol == 2 else [0, 0, 0, 0]

    t = ct.table(args.ms, readonly=False, ack=False)
    for c in args.columns:
        if c not in t.colnames():
            sys.exit(f"column {c} not in MS")
    add_column(t, args.out_column)
    times = t.getcol("TIME")
    edges = np.r_[0, np.flatnonzero(np.diff(times) != 0) + 1, len(times)]
    for r0, r1 in zip(edges[:-1], edges[1:]):
        n = r1 - r0
        a1 = t.getcol("ANTENNA1", r0, n)
        a2 = t.getcol("ANTENNA2", r0, n)
        it = np.abs(tim - times[r0]).argmin()
        Gt = G_ms[it][fidx]                                            # (nchan, nant, ndir, npol)
        out = None
        for c, i in zip(args.columns, idir):
            m = t.getcol(c, r0, n)                                     # (n, nchan, 4)
            for kk in range(4):
                ga = Gt[:, a1, i, pa[kk]].T                            # (n, nchan)
                gb = Gt[:, a2, i, pb[kk]].T
                m[:, :, kk] = ga * m[:, :, kk] * np.conj(gb)
            out = m if out is None else out + m
        t.putcol(args.out_column, out, r0, n)
    t.close()
    print(f"wrote {args.out_column} = sum of corrupted {', '.join(args.columns)}")


if __name__ == "__main__":
    main()
