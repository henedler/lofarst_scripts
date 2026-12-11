#!/usr/bin/env python3
"""Near-field RFI model for XST Measurement Sets (made with xst2ms.py).

Builds a second model column (default MODEL_RFI) for a compact emitter close to
the station, so that DDECal can solve it as an extra direction next to the sky
model (MODEL_DATA / MODEL_DATA_SUM), and subtracts that direction afterwards.

Sub-commands
------------
locate    Find the emitter by near-field beamforming on the data: a grid search
          over bearing and distance (fixed height), then a local refinement in
          (E, N, U). Writes <prefix>.json (position, sign check, channels) and
          <prefix>.png (focus map).
predict   Write MODEL_RFI = B_c(nu) * m_pq(nu) for the located position, with
          B_c the source's 2x2 coherency per channel (XX, XY, YX, YY) fitted to
          the data and m_pq the spherical-wave geometry.
subtract  Subtract only the RFI direction, G_p M_pq G_q^H with the DDECal
          solutions of that direction, from DATA into a new column, in the
          selected channels only.

Model (consistent with xst2ms.py conventions)
---------------------------------------------
Raw XST is zenith-referenced and not fringe-stopped; xst2ms phase-rotates by
exp(+i k w) to a fixed phase centre and (by default) conjugates afterwards.
For a source at position S with distances r_p = |S - X_p| the MS model is

    M_pq = B * (r0^2 / (r_p r_q)) * exp(-i s k (r_p - r_q - w_pq)),
    s = -1 for a conjugated MS (xst2ms default), +1 with --no-conjugate,

with k = 2 pi nu / c and w_pq the W column (X_q - X_p on the phase centre).
In the far-field limit and with S at the phase centre this gives M = B, as it
should. The `locate` step checks the sign on the data and warns if the
opposite one fits better.

Typical use
-----------
    nearfield_rfi.py locate   L2086797_PL610LBA_XST.MS --bearing 350 --dist 150 \
                              --channels 120-305 --prefix rfi
    nearfield_rfi.py predict  L2086797_PL610LBA_XST.MS --pos rfi.json
    DP3 ... ddecal.modeldatacolumns=[MODEL_DATA_SUM,MODEL_RFI] ddecal.mode=diagonal \
            ddecal.nchan=1 ddecal.solint=1 ddecal.h5parm=rfi_dd.h5
    nearfield_rfi.py subtract L2086797_PL610LBA_XST.MS --h5parm rfi_dd.h5 \
                              --pos rfi.json --out-column DATA_RFISUB
Then solve the delays on DATA_RFISUB.

Requires python-casacore, numpy, scipy, h5py (subtract), matplotlib (plot).
"""
import argparse
import json
import sys
import time

import numpy as np
import casacore.tables as ct

C_LIGHT = 299792458.0


# --------------------------------------------------------------------------- utils
def parse_channels(spec, nchan):
    """'36,120-130,200' -> sorted unique array of channel indices (0-based)."""
    if spec is None:
        return np.arange(nchan)
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    out = np.unique(np.array(out, int))
    return out[(out >= 0) & (out < nchan)]


def enu_basis(xyz):
    """East, North, Up unit vectors (rows) at ITRF position xyz (WGS84 geodetic)."""
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2 - f)
    x, y, z = xyz
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - e2))
    for _ in range(5):
        n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - e2 * n / (n + h)))
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return np.vstack([east, north, up])


class Station:
    def __init__(self, ms):
        t = ct.table(ms + "/ANTENNA", ack=False)
        self.xyz = t.getcol("POSITION")
        self.names = list(t.getcol("NAME"))
        t.close()
        self.centre = self.xyz.mean(0)
        self.enu_rot = enu_basis(self.centre)
        self.enu = (self.xyz - self.centre) @ self.enu_rot.T           # (nant, 3)
        self.nant = len(self.names)
        t = ct.table(ms + "/SPECTRAL_WINDOW", ack=False)
        self.freq = t.getcol("CHAN_FREQ")[0]
        t.close()

    def dist(self, src_enu):
        """Distances (..., nant) from source positions (..., 3) in local ENU."""
        d = src_enu[..., None, :] - self.enu
        return np.sqrt((d ** 2).sum(-1))


def enu_from_polar(bearing_deg, dist_m, up_m):
    b = np.radians(bearing_deg)
    return np.stack(np.broadcast_arrays(dist_m * np.sin(b), dist_m * np.cos(b), up_m), -1)


def row_chunks(ms_t, nbl_hint=None):
    """Yield (start, n) row chunks of one timestamp each (rows are time-ordered)."""
    times = ms_t.getcol("TIME")
    edges = np.flatnonzero(np.diff(times) != 0) + 1
    starts = np.r_[0, edges]
    stops = np.r_[edges, len(times)]
    for a, b in zip(starts, stops):
        yield int(a), int(b - a)


# --------------------------------------------------------------------------- data
def gather(ms, st, chans, sign, column="DATA"):
    """Per-channel visibility matrices in the geometric (w-removed) frame.

    Returns D (nsel, 4, nant, nant) complex (Hermitian per correlation pair:
    D[c, k, q, p] = conj(D[c, k', p, q]) with XY<->YX swapped), and the count.
    """
    nsel = len(chans)
    sel_index = -np.ones(len(st.freq), int)
    sel_index[chans] = np.arange(nsel)
    acc = np.zeros((nsel, 4, st.nant, st.nant), complex)
    cnt = np.zeros((nsel, 4, st.nant, st.nant))
    k = 2 * np.pi * st.freq[chans] / C_LIGHT
    t = ct.table(ms, ack=False)
    t0 = time.time()
    for r0, n in row_chunks(t):
        flag = t.getcol("FLAG", r0, n)[:, chans]                     # (n, nsel, 4)
        if flag.all():
            continue
        a1 = t.getcol("ANTENNA1", r0, n)
        a2 = t.getcol("ANTENNA2", r0, n)
        w = t.getcol("UVW", r0, n)[:, 2]
        vis = t.getcol(column, r0, n)[:, chans]
        good = ~flag & (a1 != a2)[:, None, None]
        # remove the phase-centre rotation: D = V * exp(-i s k w)
        vis = vis * np.exp(-1j * sign * k[None, :] * w[:, None])[:, :, None]
        vis = np.where(good, vis, 0)
        for c in np.flatnonzero(good.any(axis=(0, 2))):
            for kk in range(4):
                g = good[:, c, kk]
                np.add.at(acc[c, kk], (a1[g], a2[g]), vis[g, c, kk])
                np.add.at(cnt[c, kk], (a1[g], a2[g]), 1)
    t.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
    # Hermitian completion: lower triangle of corr (a,b) = conj(upper of (b,a))
    swap = [0, 2, 1, 3]
    Dh = D + np.conj(np.transpose(D[:, swap], (0, 1, 3, 2)))
    for kk in range(4):
        np.einsum("cii->ci", Dh[:, kk])[:] = 0
    print(f"  read {len(chans)} channels in {time.time() - t0:.1f} s", flush=True)
    return Dh


def focus(D, st, chans, src_enu, sign, use_amp=True):
    """Normalised coherence of XX+YY with a spherical wave from each src_enu.

    Q = sum_c |a^H D_c a| / (sum_pq |D_pq| * mean |a|^2), a_p = (r0/r_p) exp(-i s k r_p),
    averaged over channels.  src_enu: (npt, 3).  Returns (npt,).
    """
    r = st.dist(src_enu)                                               # (npt, nant)
    r0 = r.mean(-1, keepdims=True)
    amp = (r0 / r) if use_amp else np.ones_like(r)
    k = 2 * np.pi * st.freq[chans] / C_LIGHT
    Q = np.zeros(len(src_enu))
    nused = 0
    for i, kc in enumerate(k):
        Dc = D[i, 0] + D[i, 3]
        norm = np.abs(Dc).sum()
        if norm == 0:
            continue
        a = amp * np.exp(-1j * sign * kc * r)                          # (npt, nant)
        val = np.einsum("np,pq,nq->n", np.conj(a), Dc, a, optimize=True).real
        Q += np.abs(val) / (norm * (np.abs(a) ** 2).mean(-1))
        nused += 1
    return Q / max(nused, 1)


def dominance(D):
    """Fraction of ||D_I||_F^2 in the largest eigenvalue (rank-one-ness), per channel."""
    out = np.zeros(len(D))
    for i in range(len(D)):
        Dc = D[i, 0] + D[i, 3]
        f2 = (np.abs(Dc) ** 2).sum()
        if f2 == 0:
            continue
        ev = np.linalg.eigvalsh(Dc)
        out[i] = (ev ** 2).max() / f2
    return out


# --------------------------------------------------------------------------- locate
def cmd_locate(args):
    st = Station(args.ms)
    sign = -1 if args.conjugated else +1
    chans = parse_channels(args.channels, len(st.freq))
    print(f"{st.nant} antennas, {len(st.freq)} channels; reading {len(chans)} channels")
    D = gather(args.ms, st, chans, sign, args.column)
    dom = dominance(D)
    keep = dom >= args.min_dominance
    print(f"  rank-one dominance >= {args.min_dominance}: {keep.sum()} of {len(chans)} channels")
    if keep.sum() < 3:
        sys.exit("too few RFI-dominated channels; lower --min-dominance or check --channels")
    chans, D, dom = chans[keep], D[keep], dom[keep]

    # coarse polar grid
    bear = np.arange(0, 360, args.bearing_step)
    dist = np.geomspace(args.dmin, args.dmax, args.ndist)
    B, R = np.meshgrid(bear, dist, indexing="ij")
    grid = enu_from_polar(B.ravel(), R.ravel(), args.height)
    t0 = time.time()
    Q = {}
    for s in (sign, -sign):
        q = np.concatenate([focus(D, st, chans, g, s) for g in np.array_split(grid, max(1, len(grid) // 500))])
        Q[s] = q.reshape(B.shape)
    print(f"  grid search ({grid.shape[0]} points x 2 signs) in {time.time() - t0:.1f} s")
    if Q[-sign].max() > Q[sign].max():
        print(f"  WARNING: the opposite sign fits better (Q {Q[-sign].max():.3f} vs {Q[sign].max():.3f}); "
              "check --conjugated / --no-conjugate against how the MS was written")
    qg = Q[sign]
    ib, idd = np.unravel_index(np.argmax(qg), qg.shape)
    start = np.array([*enu_from_polar(bear[ib], dist[idd], args.height)])

    # far-field reference: best plane wave from the horizon at the best bearing
    far = focus(D, st, chans, enu_from_polar(bear, 1e6, args.height * 0), sign)

    # local refinement in E, N (and U unless --fix-height)
    from scipy.optimize import minimize
    def cost(p):
        e = np.array([p[0], p[1], p[2] if not args.fix_height else args.height])
        return -focus(D, st, chans, e[None], sign)[0]
    step = max(2.0, 0.05 * dist[idd])
    simplex = start + np.vstack([np.zeros(3), np.diag([step, step, 2.0])])
    res = minimize(cost, start, method="Nelder-Mead",
                   options=dict(xatol=0.2, fatol=1e-5, maxiter=800, initial_simplex=simplex))
    best = res.x.copy()
    if args.fix_height:
        best[2] = args.height
    qbest = -res.fun
    bbest = (np.degrees(np.arctan2(best[0], best[1])) + 360) % 360
    dbest = float(np.hypot(best[0], best[1]))

    # per-channel focus at the best position (diagnostic)
    qch = np.array([focus(D[i:i + 1], st, chans[i:i + 1], best[None], sign)[0] for i in range(len(chans))])

    print(f"  grid best : bearing {bear[ib]:.1f} deg, distance {dist[idd]:.1f} m, Q = {qg.max():.3f}")
    print(f"  refined   : E {best[0]:.1f} m, N {best[1]:.1f} m, U {best[2]:.1f} m "
          f"(bearing {bbest:.1f} deg, distance {dbest:.1f} m), Q = {qbest:.3f}")
    print(f"  far field : best plane wave from the horizon, bearing {bear[np.argmax(far)]:.0f} deg, Q = {far.max():.3f}")
    print(f"  per-channel Q at the best position: median {np.median(qch):.3f}, "
          f"min {qch.min():.3f} (ch {chans[np.argmin(qch)]}), max {qch.max():.3f}")

    out = dict(ms=args.ms, enu=best.tolist(), bearing_deg=bbest, distance_m=dbest,
               Q=qbest, Q_farfield=float(far.max()), sign=sign,
               conjugated=bool(args.conjugated), channels=chans.tolist(),
               channel_Q=qch.round(4).tolist(), channel_dominance=dom.round(4).tolist(),
               station_centre_itrf=st.centre.tolist(), enu_rotation=st.enu_rot.tolist())
    with open(args.prefix + ".json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"  wrote {args.prefix}.json")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(12, 5))
        ax = fig.add_subplot(1, 2, 1, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        m = ax.pcolormesh(np.radians(bear), np.log10(dist), qg.T, shading="auto", cmap="viridis")
        ax.plot(np.radians(bbest), np.log10(dbest), "r+", ms=14, mew=2)
        ax.set_rticks(np.log10([30, 100, 300, 1000, 3000]))
        ax.set_yticklabels(["30 m", "100 m", "300 m", "1 km", "3 km"])
        ax.set_title(f"near-field focus Q (height {args.height} m)")
        fig.colorbar(m, ax=ax, shrink=0.7)
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(st.freq[chans] / 1e6, qch, "o", label="focus Q at best position")
        ax2.plot(st.freq[chans] / 1e6, dom, ".", label="rank-one dominance")
        ax2.set_xlabel("frequency (MHz)")
        ax2.set_ylim(0, 1.05)
        ax2.legend()
        ax2.set_title(f"E {best[0]:.0f} m, N {best[1]:.0f} m, U {best[2]:.0f} m; far-field Q {far.max():.2f}")
        fig.tight_layout()
        fig.savefig(args.prefix + ".png", dpi=110)
        print(f"  wrote {args.prefix}.png")
    except Exception as e:                                             # plotting is optional
        print(f"  (no plot: {e})")


# --------------------------------------------------------------------------- model
def load_pos(args):
    if args.pos:
        with open(args.pos) as f:
            p = json.load(f)
        ch = p.get("channels")
        mq = getattr(args, "min_q", None)
        if ch is not None and mq is not None:
            q = np.array(p.get("channel_Q", [1.0] * len(ch)))
            ch = [c for c, qq in zip(ch, q) if qq >= mq]
            print(f"  {len(ch)} located channels with focus Q >= {mq}")
        return np.array(p["enu"]), ch
    if args.enu:
        return np.array(args.enu, float), None
    return enu_from_polar(args.bearing, args.dist, args.height), None


def geometry(st, src, use_amp=True):
    r = st.dist(src)                                                   # (nant,)
    amp = (r.mean() / r) if use_amp else np.ones_like(r)
    return r, amp


def fit_coherency(D, st, chans, src, sign, use_amp=True):
    """Least-squares 2x2 source coherency per channel, B (nsel, 4)."""
    r, amp = geometry(st, src, use_amp)
    k = 2 * np.pi * st.freq[chans] / C_LIGHT
    B = np.zeros((len(chans), 4), complex)
    iu = np.triu_indices(st.nant, 1)
    for i, kc in enumerate(k):
        a = amp * np.exp(-1j * sign * kc * r)
        m = np.outer(a, np.conj(a))[iu]
        for kk in range(4):
            d = D[i, kk][iu]
            ok = d != 0
            if ok.any():
                B[i, kk] = (d[ok] * np.conj(m[ok])).sum() / (np.abs(m[ok]) ** 2).sum()
    return B


def add_column(t, name, like="DATA"):
    if name in t.colnames():
        return
    desc = t.getcoldesc(like)
    desc["name"] = name
    dm = t.getdminfo(like)
    dm["NAME"] = name + "_dm"
    t.addcols(ct.maketabdesc(ct.makecoldesc(name, desc)), dm)
    print(f"  added column {name}")


def cmd_predict(args):
    st = Station(args.ms)
    sign = -1 if args.conjugated else +1
    src, pos_chans = load_pos(args)
    chans = parse_channels(args.channels if args.channels else
                           (",".join(map(str, pos_chans)) if (pos_chans and args.only_located) else None),
                           len(st.freq))
    print(f"source ENU {np.round(src, 1)} m; model in {len(chans)} channels")
    D = gather(args.ms, st, chans, sign, args.column)
    B = fit_coherency(D, st, chans, src, sign, not args.no_amp)
    full = np.zeros((len(st.freq), 4), complex)
    full[chans] = B
    r, amp = geometry(st, src, not args.no_amp)
    k = 2 * np.pi * st.freq / C_LIGHT
    t = ct.table(args.ms, readonly=False, ack=False)
    add_column(t, args.out_column)
    for r0, n in row_chunks(t):
        a1 = t.getcol("ANTENNA1", r0, n)
        a2 = t.getcol("ANTENNA2", r0, n)
        w = t.getcol("UVW", r0, n)[:, 2]
        ph = np.exp(-1j * sign * k[None, :] * (r[a1] - r[a2] - w)[:, None])   # (n, nchan)
        g = (amp[a1] * amp[a2])[:, None] * ph
        t.putcol(args.out_column, (g[:, :, None] * full[None]).astype(np.complex64), r0, n)
    t.close()
    pw = np.abs(B[:, 0]) + np.abs(B[:, 3])
    print(f"  wrote {args.out_column}; |XX|+|YY| per channel: median {np.median(pw):.3g}, max {pw.max():.3g}")
    np.savetxt(args.out_column + "_coherency.txt",
               np.c_[chans, st.freq[chans] / 1e6, B.real, B.imag],
               header="chan freq_MHz ReXX ReXY ReYX ReYY ImXX ImXY ImYX ImYY", fmt="%.6g")


# --------------------------------------------------------------------------- subtract
def read_soltab(h5, name, dirkey):
    """Return (val[time, freq, ant, pol], time, freq, ant names) for direction dirkey."""
    import h5py
    with h5py.File(h5, "r") as f:
        ss = f[list(f.keys())[0]]
        if name not in ss:
            return None
        g = ss[name]
        axes = g["val"].attrs["AXES"]
        axes = (axes.decode() if isinstance(axes, bytes) else str(axes)).split(",")
        val = g["val"][()]
        wgt = g["weight"][()]
        dirs = [d.decode() if isinstance(d, bytes) else str(d) for d in g["dir"][()]]
        ants = [a.decode() if isinstance(a, bytes) else str(a) for a in g["ant"][()]]
        tim, frq = g["time"][()], g["freq"][()]
    idir = [i for i, d in enumerate(dirs) if dirkey in d]
    if not idir:
        sys.exit(f"direction containing '{dirkey}' not in {name}: {dirs}")
    val = np.take(val, idir[0], axis=axes.index("dir"))
    wgt = np.take(wgt, idir[0], axis=axes.index("dir"))
    axes.remove("dir")
    if "pol" not in axes:
        val, wgt = val[..., None], wgt[..., None]
        axes.append("pol")
    order = [axes.index(a) for a in ("time", "freq", "ant", "pol")]
    val = np.transpose(val, order)
    wgt = np.transpose(wgt, order)
    val = np.where(wgt > 0, val, np.nan)
    return val, tim, frq, ants


def cmd_subtract(args):
    st = Station(args.ms)
    ph = read_soltab(args.h5parm, "phase000", args.direction)
    if ph is None:
        sys.exit("no phase000 soltab in h5parm")
    am = read_soltab(args.h5parm, "amplitude000", args.direction)
    phv, tim, frq, ants = ph
    G = (am[0] if am is not None else 1.0) * np.exp(1j * phv)          # (nt, nf, nant, npol)
    if ants != st.names:
        idx = [ants.index(n) for n in st.names]
        G = G[:, :, idx]
    npol = G.shape[-1]
    if npol not in (1, 2):
        sys.exit(f"{npol} polarisations in the h5parm: only scalar (1) or diagonal (2) solutions are supported")
    bad = ~np.isfinite(G)
    nbad = bad.sum()
    G = np.where(bad, 0, G)                                            # no subtraction where unsolved
    _, pos_chans = load_pos(args) if args.pos else (None, None)
    chans = parse_channels(args.channels if args.channels else
                           (",".join(map(str, pos_chans)) if pos_chans else None), len(st.freq))
    fidx = np.abs(st.freq[chans, None] - frq[None]).argmin(1)
    print(f"gains {G.shape} (time, freq, ant, pol); {nbad} unsolved entries skipped; "
          f"subtracting in {len(chans)} channels -> {args.out_column}")
    t = ct.table(args.ms, readonly=False, ack=False)
    add_column(t, args.out_column)
    pol_a = [0, 0, 1, 1] if npol == 2 else [0, 0, 0, 0]
    pol_b = [0, 1, 0, 1] if npol == 2 else [0, 0, 0, 0]
    for r0, n in row_chunks(t):
        data = t.getcol(args.column, r0, n)
        model = t.getcol(args.model_column, r0, n)
        a1 = t.getcol("ANTENNA1", r0, n)
        a2 = t.getcol("ANTENNA2", r0, n)
        tt = t.getcell("TIME", r0)
        it = np.abs(tim - tt).argmin()
        Gt = G[it][fidx]                                               # (nsel, nant, npol)
        for kk in range(4):
            ga = Gt[:, a1, pol_a[kk]].T                                # (n, nsel)
            gb = Gt[:, a2, pol_b[kk]].T
            data[:, chans, kk] -= ga * model[:, chans, kk] * np.conj(gb)
        t.putcol(args.out_column, data, r0, n)
    t.close()
    print("  done")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("ms")
        p.add_argument("--column", default="DATA", help="data column to read (default DATA)")
        p.add_argument("--channels", help="channel list/ranges, zero-based, e.g. '36,120-305'")
        g = p.add_mutually_exclusive_group()
        g.add_argument("--conjugated", dest="conjugated", action="store_true", default=True,
                       help="MS written conjugated (xst2ms default)")
        g.add_argument("--no-conjugate", dest="conjugated", action="store_false",
                       help="MS written with xst2ms --no-conjugate")

    def position(p):
        p.add_argument("--pos", help="json from 'locate'")
        p.add_argument("--enu", nargs=3, type=float, metavar=("E", "N", "U"), help="source position (m)")
        p.add_argument("--bearing", type=float, default=350.0, help="deg from north, clockwise")
        p.add_argument("--dist", type=float, default=150.0, help="horizontal distance (m)")
        p.add_argument("--height", type=float, default=0.0, help="height above mean antenna height (m)")

    p = sub.add_parser("locate", help="find the emitter by near-field beamforming")
    common(p)
    p.add_argument("--height", type=float, default=0.0, help="height for the grid search (m)")
    p.add_argument("--fix-height", action="store_true", help="do not refine the height")
    p.add_argument("--bearing-step", type=float, default=1.0)
    p.add_argument("--dmin", type=float, default=20.0)
    p.add_argument("--dmax", type=float, default=5000.0)
    p.add_argument("--ndist", type=int, default=80)
    p.add_argument("--min-dominance", type=float, default=0.5,
                   help="keep channels whose largest eigenvalue holds this fraction of the power")
    p.add_argument("--prefix", default="rfi")
    p.set_defaults(func=cmd_locate)

    p = sub.add_parser("predict", help="write the near-field model column")
    common(p)
    position(p)
    p.add_argument("--only-located", action="store_true",
                   help="model only the channels used by 'locate' (others zero)")
    p.add_argument("--min-q", type=float, help="with --pos: keep only located channels with focus Q >= this")
    p.add_argument("--no-amp", action="store_true", help="no 1/r amplitude term")
    p.add_argument("--out-column", default="MODEL_RFI")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("subtract", help="subtract the RFI direction using DDECal solutions")
    common(p)
    p.add_argument("--pos", help="json from 'locate' (its channels are the default selection)")
    p.add_argument("--h5parm", required=True)
    p.add_argument("--direction", default="MODEL_RFI", help="substring of the direction name")
    p.add_argument("--model-column", default="MODEL_RFI")
    p.add_argument("--min-q", type=float, help="with --pos: keep only located channels with focus Q >= this")
    p.add_argument("--out-column", default="DATA_RFISUB")
    p.set_defaults(func=cmd_subtract)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
