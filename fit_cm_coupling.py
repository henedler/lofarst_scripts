#!/usr/bin/env python3
"""Fit the common-mode coupling c of the LBA dipoles together with the bandpass.

Model (per channel, receptor p = (antenna, pol), see predict_lfsm_ms.py --cm-eep-dir):
    v_p  = g_p (e_p + c_p m_p)
    V_pq = g_p conj(g_q) [ EE + c_p CE + conj(c_q) EC + c_p conj(c_q) CC ]
with EE/CE/EC/CC read from MODEL, MODEL_CE, MODEL_EC, MODEL_CC (in MS convention,
e.g. MODEL = MODEL_DATA_SUM_SCALED), g a diagonal complex gain per receptor (the
bandpass) and c the fraction of the common mode that reaches the output.
All four correlations are used (the XY/YX leakage is where c shows most).

Per channel:
  1. gains only (c = 0), StEFCal-type iterations      -> residual "before"
  2. alternating gain and c updates until converged   -> residual "after"
c is solved per receptor (--c-mode dipole), one per polarisation (pol, default) or
one for all (global). Antennas given with --exclude-antennas (e.g. "0-23", the inner
ring whose common-mode simulation is not trusted yet) keep c = 0; their gains are
solved normally.

Output (in --outdir):
  cm_coupling.npz   freq, c (nchan, nant, 2), g (nchan, nchunk, nant, 2), residuals, c errors
  cm_coupling.txt   per channel: residual rms before/after (parallel / cross hands), c per pol
  cm_coupling.png   |c| and phase of c vs frequency, residual ratio after/before
and (unless --no-write) the corrected data
  OUT_COLUMN = V / (g_p conj(g_q)) - (c_p CE + conj(c_q) EC + c_p conj(c_q) CC)
i.e. bandpass-corrected data with the common-mode contribution of the sky model subtracted.

Usage:
    fit_cm_coupling.py MS [--data-column DATA] [--model MODEL_DATA_SUM_SCALED]
                       [--c-mode pol|dipole|global] [--exclude-antennas 0-23] [--uvmmin 15]
                       [--solint 0] [--fit-range 30-80] [--out-column CORRECTED_DATA_CM] [--outdir .]
"""
import argparse
import os
import sys

import numpy as np
from casacore import tables as ct

C_LIGHT = 299792458.0


def parse_ranges(s, n):
    out = set()
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return np.array(sorted(x for x in out if 0 <= x < n), dtype=int)


def ensure_column(ms, column, like="DATA", comment=""):
    if column in ms.colnames():
        return
    desc = ms.getcoldesc(like)
    desc["comment"] = comment
    ms.addcols(ct.maketabdesc(ct.makecoldesc(column, desc)))
    print(f"added column {column}")


# ---------------------------------------------------------------- data
def read_channels(ms, data_col, model_cols, uvmmin, solint):
    """collect, per channel, the unflagged cross-correlations in both orientations (p,q) and (q,p),
    flattened over correlations: arrays V, EE, CE, EC, CC, p, q, chunk"""
    times = ms.getcol("TIME")
    dds = ms.getcol("DATA_DESC_ID")
    utimes = np.unique(times)
    chunk_of_time = {t: (i // solint if solint > 0 else 0) for i, t in enumerate(utimes)}
    nchunk = max(chunk_of_time.values()) + 1
    blocks, per_chan = [], {}
    for tval, dd in sorted(set(zip(times, dds))):
        rows = np.where((times == tval) & (dds == dd))[0]
        r0, nrow = rows[0], rows[-1] - rows[0] + 1
        assert nrow == len(rows), "rows of a block must be contiguous"
        flag = ms.getcol("FLAG", r0, nrow)
        chans = np.where(~flag.all(axis=(0, 2)))[0]
        blocks.append((r0, nrow, dd))
        if not len(chans):
            continue
        a1 = ms.getcol("ANTENNA1", r0, nrow)
        a2 = ms.getcol("ANTENNA2", r0, nrow)
        uvw = ms.getcol("UVW", r0, nrow)
        rowsel = (a1 != a2) & (np.hypot(uvw[:, 0], uvw[:, 1]) >= uvmmin)
        cols = {k: ms.getcol(c, r0, nrow) for k, c in [("V", data_col)] + list(model_cols.items())}
        ck = chunk_of_time[tval]
        for c in chans:
            ok = rowsel[:, None] & ~flag[:, c, :]                          # (nrow, 4)
            r, k = np.nonzero(ok)
            i, j = k // 2, k % 2
            p = 2 * a1[r] + i
            q = 2 * a2[r] + j
            d = per_chan.setdefault((dd, c), {x: [] for x in ("V", "EE", "CE", "EC", "CC", "p", "q", "t")})
            V = cols["V"][r, c, k]
            EE = cols["EE"][r, c, k]
            CE = cols["CE"][r, c, k]
            EC = cols["EC"][r, c, k]
            CC = cols["CC"][r, c, k]
            # orientation (p, q) and (q, p): V_qp = conj(V_pq), EE likewise, CE_qp = conj(EC_pq), CC_qp = conj(CC_pq)
            d["V"] += [V, np.conj(V)]
            d["EE"] += [EE, np.conj(EE)]
            d["CE"] += [CE, np.conj(EC)]
            d["EC"] += [EC, np.conj(CE)]
            d["CC"] += [CC, np.conj(CC)]
            d["p"] += [p, q]
            d["q"] += [q, p]
            d["t"] += [np.full(len(p), ck), np.full(len(p), ck)]
    for key, d in per_chan.items():
        for x in d:
            d[x] = np.concatenate(d[x]).astype(np.complex128 if x not in ("p", "q", "t") else np.int64)
    return blocks, per_chan, nchunk


# ---------------------------------------------------------------- solver
class ChannelSolver:
    def __init__(self, d, nrec, nchunk, c_mode, fixed):
        self.d, self.nrec, self.nchunk = d, nrec, nchunk
        self.c_mode = c_mode
        self.free = np.ones(nrec, bool)
        self.free[fixed] = False
        self.tp = d["t"] * nrec + d["p"]
        self.tq = d["t"] * nrec + d["q"]
        self.g = np.ones(nchunk * nrec, dtype=np.complex128)
        self.c = np.zeros(nrec, dtype=np.complex128)
        self.ngain = 0

    def bracket(self, c):
        d = self.d
        cp, cq = c[d["p"]], np.conj(c[d["q"]])
        return d["EE"] + cp * d["CE"] + cq * d["EC"] + cp * cq * d["CC"]

    def gain_step(self):
        M = self.bracket(self.c)
        z = np.conj(self.g[self.tq]) * M
        n = self.nchunk * self.nrec
        num = np.bincount(self.tp, weights=(np.conj(z) * self.d["V"]).real, minlength=n) \
            + 1j * np.bincount(self.tp, weights=(np.conj(z) * self.d["V"]).imag, minlength=n)
        den = np.bincount(self.tp, weights=np.abs(z) ** 2, minlength=n)
        new = np.where(den > 0, num / np.where(den > 0, den, 1), self.g)
        self.ngain += 1
        self.g = new if self.ngain % 2 else 0.5 * (self.g + new)          # StEFCal: average every other step

    def c_step(self):
        d = self.d
        gg = self.g[self.tp] * np.conj(self.g[self.tq])
        cq = np.conj(self.c[d["q"]])
        R = d["V"] - gg * (d["EE"] + cq * d["EC"])
        u = gg * (d["CE"] + cq * d["CC"])
        w = np.conj(u) * R
        num = np.bincount(d["p"], weights=w.real, minlength=self.nrec) \
            + 1j * np.bincount(d["p"], weights=w.imag, minlength=self.nrec)
        den = np.bincount(d["p"], weights=np.abs(u) ** 2, minlength=self.nrec)
        self.den = den
        new = np.zeros(self.nrec, dtype=np.complex128)
        if self.c_mode == "dipole":
            ok = self.free & (den > 0)
            new[ok] = num[ok] / den[ok]
        else:
            groups = [np.arange(self.nrec) % 2 == i for i in (0, 1)] if self.c_mode == "pol" \
                else [np.ones(self.nrec, bool)]
            for grp in groups:
                sel = grp & self.free
                if den[sel].sum() > 0:
                    new[sel] = num[sel].sum() / den[sel].sum()
        self.c = 0.5 * (self.c + new)

    def residual(self):
        d = self.d
        r = d["V"] - self.g[self.tp] * np.conj(self.g[self.tq]) * self.bracket(self.c)
        par = (d["p"] % 2) == (d["q"] % 2)
        rms = lambda x: float(np.sqrt(np.mean(np.abs(x) ** 2))) if len(x) else np.nan
        return {"par": rms(r[par]), "cross": rms(r[~par]), "all": rms(r),
                "V_par": rms(d["V"][par]), "V_cross": rms(d["V"][~par])}

    def c_error(self, rms_all):
        """1-sigma error of c from the residual and the curvature (per receptor or per group)"""
        den = getattr(self, "den", np.zeros(self.nrec))
        err = np.full(self.nrec, np.nan)
        if self.c_mode == "dipole":
            ok = self.free & (den > 0)
            err[ok] = rms_all / np.sqrt(den[ok])
        else:
            groups = [np.arange(self.nrec) % 2 == i for i in (0, 1)] if self.c_mode == "pol" \
                else [np.ones(self.nrec, bool)]
            for grp in groups:
                sel = grp & self.free
                if den[sel].sum() > 0:
                    err[sel] = rms_all / np.sqrt(den[sel].sum())
        return err

    def solve(self, maxiter, tol, fit_c):
        for it in range(maxiter):                                       # 1. gains only
            g0 = self.g.copy()
            self.gain_step()
            if np.max(np.abs(self.g - g0)) < tol * np.max(np.abs(self.g)):
                break
        before = self.residual()
        n1 = it + 1
        if not fit_c:
            return before, before, n1, 0
        for it in range(maxiter):                                       # 2. gains and c
            g0, c0 = self.g.copy(), self.c.copy()
            self.gain_step()
            self.c_step()
            dg = np.max(np.abs(self.g - g0)) / np.max(np.abs(self.g))
            dc = np.max(np.abs(self.c - c0))
            if dg < tol and dc < tol:
                break
        return before, self.residual(), n1, it + 1


# ---------------------------------------------------------------- output
def write_corrected(ms, blocks, out_column, data_col, model_cols, sol, nant):
    """OUT = V / (g_p conj(g_q)) - (c_p CE + conj(c_q) EC + c_p conj(c_q) CC); unsolved channels: V"""
    ensure_column(ms, out_column, comment="bandpass-corrected data minus common-mode model (fit_cm_coupling.py)")
    times = ms.getcol("TIME")
    utimes = list(np.unique(times))
    for r0, nrow, dd in blocks:
        V = ms.getcol(data_col, r0, nrow)
        out = V.copy()
        a1 = ms.getcol("ANTENNA1", r0, nrow)
        a2 = ms.getcol("ANTENNA2", r0, nrow)
        tidx = utimes.index(ms.getcell("TIME", r0))
        chans = [c for (d_, c) in sol if d_ == dd]
        if chans:
            cols = {k: ms.getcol(cn, r0, nrow) for k, cn in model_cols.items()}
        for c in chans:
            s = sol[(dd, c)]
            ck = tidx // s["solint"] if s["solint"] > 0 else 0
            g = s["g"].reshape(-1, nant, 2)[ck]                                                  # (nant, 2)
            cc = s["c"].reshape(nant, 2)
            for k in range(4):
                i, j = k // 2, k % 2
                gp, gq = g[a1, i], np.conj(g[a2, j])
                cp, cq = cc[a1, i], np.conj(cc[a2, j])
                cm = cp * cols["CE"][:, c, k] + cq * cols["EC"][:, c, k] + cp * cq * cols["CC"][:, c, k]
                good = np.abs(gp * gq) > 0
                out[:, c, k] = np.where(good, V[:, c, k] / np.where(good, gp * gq, 1) - cm, V[:, c, k])
        ms.putcol(out_column, out, r0, nrow)


def plot(path, freq, c, cerr, res0, res1, c_mode, excluded, nant):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    col = {0: "#257de0", 1: "#f47230"}
    f = freq / 1e6
    fig, ax = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True, constrained_layout=True)
    free = np.setdiff1d(np.arange(nant), excluded)
    for i, name in ((0, "X"), (1, "Y")):
        ci = c[:, free, i]
        if c_mode == "dipole":
            amp = np.abs(ci)
            med = np.nanmedian(amp, axis=1)
            lo, hi = np.nanpercentile(amp, [16, 84], axis=1)
            ax[0].fill_between(f, lo, hi, color=col[i], alpha=0.2, lw=0)
            ax[0].plot(f, med, "-o", ms=3, color=col[i], label=f"{name}: median over dipoles (16-84%)")
            ph = np.degrees(np.angle(np.nanmedian(ci.real, axis=1) + 1j * np.nanmedian(ci.imag, axis=1)))
            ax[1].plot(f, ph, "o", ms=3, color=col[i], label=name)
        else:
            v = ci[:, 0]
            e = cerr[:, free[0], i]
            ax[0].errorbar(f, np.abs(v), yerr=e, fmt="-o", ms=3, color=col[i], label=name)
            ax[1].plot(f, np.degrees(np.angle(v)), "o", ms=3, color=col[i], label=name)
    ax[0].set_ylabel("|c|")
    ax[0].legend(frameon=False)
    ax[0].set_title(f"common-mode coupling c ({c_mode}"
                    + (f", c = 0 for {len(excluded)} excluded antennas" if len(excluded) else "") + ")",
                    loc="left", fontsize=10)
    ax[1].set_ylabel("arg c (deg)")
    ax[1].set_ylim(-180, 180)
    ax[1].set_yticks([-180, -90, 0, 90, 180])
    for key, name, color in (("cross", "cross hands (XY, YX)", "#257de0"), ("par", "parallel hands (XX, YY)", "#00b894")):
        r0 = np.array([r[key] for r in res0])
        r1 = np.array([r[key] for r in res1])
        ax[2].plot(f, r1 / r0, "-o", ms=3, color=color, label=name)
    ax[2].axhline(1, color="#666666", lw=0.8)
    ax[2].set_ylabel("residual rms: with c / without c")
    ax[2].set_xlabel("Frequency (MHz)")
    ax[2].legend(frameon=False)
    for a in ax:
        a.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms")
    ap.add_argument("--data-column", default="DATA")
    ap.add_argument("--model", default="MODEL_DATA_SUM_SCALED",
                    help="EE model column; MODEL_CE, MODEL_EC, MODEL_CC must exist too")
    ap.add_argument("--c-mode", choices=["pol", "dipole", "global"], default="pol",
                    help="one c per polarisation (default), per dipole and polarisation, or one for all")
    ap.add_argument("--exclude-antennas", default="",
                    help="antenna indices with c = 0, e.g. 0-23 (inner ring of CS002)")
    ap.add_argument("--uvmmin", type=float, default=15.0, help="minimum baseline length (m), as the DP3 solves")
    ap.add_argument("--solint", type=int, default=0, help="time slots per gain solution (0: one for all)")
    ap.add_argument("--fit-range", default=None,
                    help="fit c only in this range (MHz), e.g. 55-70; elsewhere c = 0 (gains only)")
    ap.add_argument("--maxiter", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out-column", default="CORRECTED_DATA_CM")
    ap.add_argument("--no-write", action="store_true", help="do not write the corrected column")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    ms = ct.table(args.ms, readonly=args.no_write, ack=False)
    nant = ct.table(args.ms + "/ANTENNA", ack=False).nrows()
    model_cols = {"EE": args.model, "CE": args.model + "_CE", "EC": args.model + "_EC", "CC": args.model + "_CC"}
    missing = [c for c in [args.data_column] + list(model_cols.values()) if c not in ms.colnames()]
    if missing:
        sys.exit(f"missing columns: {missing} (predict_lfsm_ms.py --cm-eep-dir writes the _CE/_EC/_CC columns)")
    excluded = parse_ranges(args.exclude_antennas, nant)
    fixed = np.concatenate([2 * excluded, 2 * excluded + 1]).astype(int)
    frange = tuple(float(x) for x in args.fit_range.split("-")) if args.fit_range else None
    spw = ct.table(args.ms + "/SPECTRAL_WINDOW", ack=False)
    ddesc = ct.table(args.ms + "/DATA_DESCRIPTION", ack=False).getcol("SPECTRAL_WINDOW_ID")

    print(f"{args.ms}: data {args.data_column}, model {args.model} (+_CE/_EC/_CC), c per {args.c_mode}, "
          f"excluded antennas {excluded.tolist() or 'none'}, uvmmin {args.uvmmin} m, "
          f"fit range {args.fit_range or 'all'}")
    blocks, per_chan, nchunk = read_channels(ms, args.data_column, model_cols, args.uvmmin, args.solint)
    print(f"{len(per_chan)} channels with data, {nchunk} gain interval(s) per channel")

    keys = sorted(per_chan, key=lambda k: spw.getcell("CHAN_FREQ", int(ddesc[k[0]]))[k[1]])
    freq, cs, cerrs, gs, res0, res1, sol = [], [], [], [], [], [], {}
    os.makedirs(args.outdir, exist_ok=True)
    txt = open(os.path.join(args.outdir, "cm_coupling.txt"), "w")
    hdr = (f"# fit_cm_coupling.py {args.ms}: data {args.data_column}, model {args.model}, c-mode {args.c_mode}, "
           f"excluded {excluded.tolist()}\n"
           "# residual rms relative to the data rms (parallel hands XX/YY, cross hands XY/YX), "
           "before = gains only, after = gains + c; c: median over the free receptors of each pol\n"
           f"# {'freq_MHz':>9} {'nvis':>7} {'it_g':>5} {'it_c':>5} {'bef_par':>8} {'bef_x':>8} {'aft_par':>8} "
           f"{'aft_x':>8} {'|cX|':>7} {'argcX':>7} {'e_cX':>7} {'|cY|':>7} {'argcY':>7} {'e_cY':>7}\n")
    txt.write(hdr)
    print(hdr.rstrip())
    for key in keys:
        f = spw.getcell("CHAN_FREQ", int(ddesc[key[0]]))[key[1]]
        fit_c = frange is None or frange[0] <= f / 1e6 <= frange[1]
        s = ChannelSolver(per_chan[key], 2 * nant, nchunk, args.c_mode, fixed)
        r0, r1, n1, n2 = s.solve(args.maxiter, args.tol, fit_c)
        err = s.c_error(r1["all"]) if fit_c else np.full(2 * nant, np.nan)
        c2 = s.c.reshape(nant, 2)
        e2 = err.reshape(nant, 2)
        free = np.setdiff1d(np.arange(nant), excluded)
        cmed = [np.median(c2[free, i].real) + 1j * np.median(c2[free, i].imag) for i in (0, 1)]
        emed = [np.nanmedian(e2[free, i]) if fit_c else np.nan for i in (0, 1)]
        line = (f"  {f / 1e6:9.4f} {len(per_chan[key]['V']):7d} {n1:5d} {n2:5d} "
                f"{r0['par'] / r0['V_par']:8.4f} {r0['cross'] / r0['V_cross']:8.4f} "
                f"{r1['par'] / r1['V_par']:8.4f} {r1['cross'] / r1['V_cross']:8.4f} "
                + " ".join(f"{abs(cm):7.4f} {np.degrees(np.angle(cm)):7.1f} {em:7.4f}" for cm, em in zip(cmed, emed)))
        txt.write(line + "\n")
        print(line, flush=True)
        freq.append(f)
        cs.append(c2)
        cerrs.append(e2)
        gs.append(s.g.reshape(nchunk, nant, 2))
        res0.append(r0)
        res1.append(r1)
        sol[key] = {"g": s.g, "c": s.c, "solint": args.solint}
    txt.close()
    freq = np.array(freq)
    np.savez(os.path.join(args.outdir, "cm_coupling.npz"), freq=freq, c=np.array(cs), c_err=np.array(cerrs),
             g=np.array(gs), excluded=excluded, c_mode=args.c_mode,
             res_before=np.array([[r["par"], r["cross"], r["V_par"], r["V_cross"]] for r in res0]),
             res_after=np.array([[r["par"], r["cross"], r["V_par"], r["V_cross"]] for r in res1]))
    plot(os.path.join(args.outdir, "cm_coupling.png"), freq, np.array(cs), np.array(cerrs), res0, res1,
         args.c_mode, excluded, nant)
    print(f"wrote {args.outdir}/cm_coupling.txt, .npz, .png")
    if not args.no_write:
        write_corrected(ms, blocks, args.out_column, args.data_column, model_cols, sol, nant)
        print(f"wrote {args.out_column}")
    ms.close()


if __name__ == "__main__":
    main()
