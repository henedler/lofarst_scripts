#!/usr/bin/env python3
"""Predict MODEL_DATA in an XST measurement set (made with xst2ms.py) with the
sky and antenna model of lofar_station_calibration (lofstatcal).

The model is computed exactly as in lofstatcal's calibration
(lofstatcal.visibility.model.worker_generate_corrected_visibilities):
  - diffuse sky from the LWA Low Frequency Sky Model (pygdsm), healpix sky_nside,
    with the compact sources cut out (simulate_station_visibilities /
    generate_vis_from_diffuse_background),
  - Cas A and Cyg A (default) plus the Sun as separate sources with the
    de Gasperin et al. (2020) spectra (generate_vis_from_sources). lofstatcal's
    solar spectrum, 1.94e-4 f[MHz]^1.992, is in solar flux units, so it is
    converted to Jy (x 1e4) via lofstatcal's solar_flux_scaling,
  - per-antenna embedded element patterns applied to every sky pixel/source
    (generate_and_apply_eeps), by default lofstatcal's own EEP interpolators,
    which are built and cached on disk on the first run and re-used afterwards,
  - lofstatcal's station geometry (lofarantpos), baselines and antenna order.

The resulting raw-convention coherency matrices (96x96x2x2 per channel, one
per XST subband at its own snapshot time) are then
  1. converted to Jy and to the MS convention I = (XX+YY)/2:
     lofstatcal works in Kelvin per sky pixel with the flux split over both
     polarisations, so the model is multiplied by 2 x (Jy per K of a pixel),
  2. put through exactly the transform xst2ms.py applies to the data: phase
     rotation to the MS phase centre with the MS UVWs, and complex conjugation
     (default; --no-conjugate if the MS was made with --no-conjugate).

Only the channels that hold data in a snapshot are predicted. Fully flagged
rows get a zero model.

Output columns (one per sky component, for direction-dependent solves, e.g.
DP3 ddecal with modeldatacolumns=[MODEL_CASA,MODEL_CYGA,MODEL_SKY]):
  --split-columns "Cas A=MODEL_CASA,Cyg A=MODEL_CYGA,SKY=MODEL_SKY" (default)
maps lofstatcal components to MS columns. SKY is the diffuse LFSM sky, from
which every modelled compact source is cut out (pixels within 3 deg replaced
by the mean within 5 deg, lofstatcal's subtract_compact_sources_from_pygdsm_map),
so each part of the sky is in exactly one column. Components that are not
mapped (e.g. the Sun) are added to the SKY column. Every component is
multiplied by the EEPs separately. --column NAME additionally writes the sum
of all components; --split-columns NONE writes only that sum (old behaviour).

lofstatcal cuts a compact source out of the diffuse map only while it is
above object_elevation_cutoff (default 20 deg in lofstatcal); below that it
would stay in the LFSM and land in the SKY column. This script therefore sets
the source and diffuse-sky elevation cutoffs to the same value
(--elevation-cutoff, default 5 deg), so a source is either its own component
or below the horizon of the model.

Common mode (--cm-eep-dir DIR, needs --model-source EEP):
A dipole's output is modelled as v = e + c m, with e the differential-mode response
(the EEPs above) and m the common-mode response of its two arms, read from a second
EEP set in the same format (made with make_vcm_eeps.py). c (unknown, per dipole and
polarisation, fitted later by fit_cm_coupling.py) is how much of the common mode the
receiver lets through. Per sky component, besides the usual column COL (= EE, <e_p e_q*>)
three more columns are written:
    COL_CE  <m_p e_q*>     multiplied by c_p        in the visibility model
    COL_EC  <e_p m_q*>     multiplied by conj(c_q)
    COL_CC  <m_p m_q*>     multiplied by c_p conj(c_q)
so that  V_pq = EE + c_p CE + conj(c_q) EC + c_p conj(c_q) CC  (per correlation, c_p
the coefficient of the receptor (antenna, pol) of the row's first antenna). All
columns get the same units, phase rotation and conjugation as the data, so the
model holds in MS convention (with c the conjugate of the raw-convention value if
the MS was conjugated). --cm-only writes only the three new columns per component
(the EE columns of an earlier prediction stay as they are).

Usage:
    predict_lfsm_ms.py MS [--split-columns ...] [--column MODEL_DATA] [--model-source EEP]
                          [--sources "Cas A,Cyg A"] [--bodies SUN] [--sky-nside 64]
                          [--no-diffuse-sky] [--processes 1] [--no-conjugate]
                          [--cm-eep-dir DIR [--cm-only]]

The EEP model needs the same set-up as lofstatcal itself: EEP files in EEP_DIR
(or lofstatcal's default location), interpolator cache in INTERP_CACHE_DIR.
Requires lofstatcal (pip install of lofar_station_calibration) and python-casacore.
"""
import argparse
import datetime
import os
import sys

import numpy as np
from casacore import tables as ct
import astropy
from astropy.utils.iers import conf
conf.auto_max_age = None

C_LIGHT = 299792458.0
SB_WIDTH = 100e6 / 512                     # LBA (10_90 / 30_90), 200 MHz clock
SFU_TO_JY = 1e4                            # 1 solar flux unit = 1e4 Jy


def jy_per_kelvin(pixel_area_deg2, freq_MHz):
    """Flux density (Jy) of a pixel of the given area per Kelvin of brightness temperature.
    lofstatcal's kelvin_to_Jy(x, area, f) returns x divided by this factor, so we use its inverse."""
    from lofstatcal.misc.sources import kelvin_to_Jy
    return 1.0 / kelvin_to_Jy(1.0, pixel_area_deg2, freq_MHz)


def ensure_column(ms, column, comment="lofstatcal sky x EEP model (predict_lfsm_ms.py)"):
    if column in ms.colnames():
        return
    desc = ms.getcoldesc("DATA")
    desc["comment"] = comment
    ms.addcols(ct.maketabdesc(ct.makecoldesc(column, desc)))
    print(f"added column {column}")


def mjd_seconds_to_datetime(t):
    return datetime.datetime(1858, 11, 17) + datetime.timedelta(seconds=float(t))


def run_worker(config, inputs, worker_id, cm_eep_dir=None):
    from astropy.utils.iers import conf                                     # also in joblib worker processes
    conf.auto_max_age = None
    if cm_eep_dir:
        return run_worker_cm(config, inputs, worker_id, cm_eep_dir)
    from lofstatcal.visibility.model import worker_generate_corrected_visibilities
    return worker_generate_corrected_visibilities(config, inputs, worker_id)


# ---------------------------------------------------------------- common mode
def make_interpolator(config, station_name, path_to_eeps=None):
    from lofstatcal.visibility.antenna_corrections.eep import EEPInterpolator
    interp = EEPInterpolator(path_to_eeps=path_to_eeps, num_threads=config["parallel_threads"], station=station_name,
                             single_antenna_solution=config["single_antenna_sampling"])
    # lofstatcal's SkyInterpolator keeps its loaded interpolators in a class attribute (one dict shared by all
    # instances, keyed by frequency block), so a second EEP set in the same process would silently use the
    # first one's interpolators. Give every instance its own dict.
    si = interp.sky_interpolator
    si.interps = {k: None for k in si.interps_metadata}
    return interp


def sample_eeps(interp, freq_Hz, altaz):
    """EEP Jones matrices (ant, pixel, pol, photon) for the directions of a component,
    sampled exactly as lofstatcal's generate_and_apply_eeps does"""
    w, _ = interp.sample_altaz_eeps(np.array([freq_Hz / 1e6]), np.array([altaz.alt.deg]), np.array([altaz.az.deg]))
    return np.ascontiguousarray(w[:, 0])


def _receptor_matrix(u, w):
    """(2 nant, 2 npix) matrix M[(a,i),(p,k)] = u[a,p] w[a,p,i,k]"""
    nant, npix = u.shape
    return (w.transpose(0, 2, 1, 3) * u[:, None, :, None]).reshape(2 * nant, 2 * npix)


def _to_vis(mat, nant):
    """(2 nant, 2 nant) -> (nant, nant, 2, 2)"""
    return mat.reshape(nant, 2, nant, 2).transpose(0, 2, 1, 3)


def cm_terms(vis, E, C):
    """EE = <e_p e_q*>, CE = <m_p e_q*>, CC = <m_p m_q*> (raw convention, full nant x nant x 2 x 2)
    for one sky component: vis (nant, nant, npix) = A_pix exp(2 pi i b_pq . l / lambda), E/C (nant, npix, 2, 2).

    vis is separable, vis[p,q,pix] = A g_p conj(g_q), so with u_p = vis[p,0] / sqrt(vis[0,0]) every term is
    a matrix product. Falls back to a direct sum if the separation does not reproduce vis."""
    nant, _, npix = vis.shape
    A = vis[0, 0].real.astype(np.float64)
    good = A > 0
    u = np.zeros((nant, npix), dtype=np.complex128)
    u[:, good] = vis[:, 0, good] / np.sqrt(A[good])
    rng = np.random.default_rng(1)
    pp, qq = rng.integers(0, nant, 64), rng.integers(0, nant, 64)
    test = u[pp] * np.conj(u[qq])
    ref = vis[pp, qq].astype(np.complex128)
    if np.max(np.abs(test - ref)) > 1e-3 * max(np.max(np.abs(ref)), 1e-30):
        return _cm_terms_direct(vis, E, C)
    me = _receptor_matrix(u, E.astype(np.complex128))
    mc = _receptor_matrix(u, C.astype(np.complex128))
    return {"EE": _to_vis(me @ me.conj().T, nant),
            "CE": _to_vis(mc @ me.conj().T, nant),
            "CC": _to_vis(mc @ mc.conj().T, nant)}


def _cm_terms_direct(vis, E, C):
    """direct sum over pixels (slow, only if vis is not separable)"""
    out = {}
    for name, (W1, W2) in {"EE": (E, E), "CE": (C, E), "CC": (C, C)}.items():
        # R[a,b,i,j] = sum_pix vis[a,b,pix] sum_k W1[a,pix,i,k] conj(W2[b,pix,j,k])
        out[name] = np.einsum("abp,apik,bpjk->abij", vis, W1, np.conj(W2), optimize=True)
    return out


def run_worker_cm(config, inputs, worker_id, cm_eep_dir):
    """like lofstatcal's worker_generate_corrected_visibilities, but with the common-mode terms"""
    import tqdm
    from lofstatcal.visibility.model import simulate_station_visibilities
    from lofstatcal.visibility.antenna_corrections._apply import _apply_vis_corrections
    if not inputs:
        return []
    station_name = f"{inputs[0]['metadata']['station_name']}{inputs[0]['metadata']['antenna_set']}"
    e_interp = make_interpolator(config, station_name)
    c_interp = make_interpolator(config, station_name, cm_eep_dir)
    res, checked = [], False
    for inp in tqdm.tqdm(inputs, desc=f"Vis model + common mode {worker_id - 2}", position=worker_id):
        sim = simulate_station_visibilities(**inp)
        f = sim["freq_Hz"]
        terms = {}
        for comp, (altaz, vis) in sim["model_vis"].items():
            E = sample_eeps(e_interp, f, altaz)
            C = sample_eeps(c_interp, f, altaz)
            terms[comp] = cm_terms(vis, E, C)
            if not checked:                                              # EE must equal lofstatcal's own result
                # (on and above the diagonal: lofstatcal fills q < p with conj(R_pq) without transposing the
                # 2x2 polarisation matrix, so its XY/YX are swapped there; rows of xst2ms MSs have p <= q)
                ref = _apply_vis_corrections(model_vis=np.ascontiguousarray(vis), eep_weights=E)
                iu = np.triu_indices(ref.shape[0])
                dev = np.max(np.abs(terms[comp]["EE"][iu] - ref[iu])) / np.max(np.abs(ref))
                print(f"  check: EE vs lofstatcal for {comp} at {f / 1e6:.2f} MHz: max rel. deviation {dev:.1e}",
                      flush=True)
                if dev > 1e-3:
                    raise RuntimeError("the common-mode terms do not reproduce lofstatcal's EE model")
                checked = True
        res.append({"model_vis_sources": {k: v["EE"] for k, v in terms.items()},
                    "cm_terms": {k: (v["CE"], v["CC"]) for k, v in terms.items()},
                    "freq_Hz": f})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ms")
    ap.add_argument("--split-columns", default="Cas A=MODEL_CASA,Cyg A=MODEL_CYGA,SKY=MODEL_SKY",
                    help="component=COLUMN pairs; SKY = diffuse sky + all unmapped components; NONE = no split")
    ap.add_argument("--column", default=None,
                    help="also write the sum of all components to this column (default: MODEL_DATA if "
                         "--split-columns NONE, otherwise not written)")
    ap.add_argument("--elevation-cutoff", type=float, default=5.0,
                    help="elevation (deg) below which neither compact sources nor diffuse-sky pixels are modelled")
    ap.add_argument("--station", help="station name, e.g. CS002 or CS002LBA (default: from the MS)")
    ap.add_argument("--antenna-set", default="LBA")
    ap.add_argument("--antenna-band", default="10_90", help="filter, for lofstatcal's subband frequencies")
    ap.add_argument("--model-source", default="EEP",
                    help="lofstatcal antenna model: EEP (default), EB_LOBES, EB_HAMAKER, EB_UNITARY, DB_HAMAKER")
    ap.add_argument("--no-eeps", action="store_true", help="no antenna response at all (use_eeps=False)")
    ap.add_argument("--sources", default="Cas A,Cyg A",
                    help="comma-separated lofstatcal source names (Cas A, Cyg A, Tau A, Vir A) or NONE")
    ap.add_argument("--bodies", default="SUN", help="comma-separated solar-system bodies (SUN, MOON, JUPITER) or NONE")
    ap.add_argument("--sky-nside", type=int, default=64,
                    help="healpix resolution of the diffuse sky (default 64 = native grid of the 5.1 deg LFSM; lofstatcal default 32; ~3 GB per process)")
    ap.add_argument("--no-diffuse-sky", action="store_true", help="only the compact sources, no LFSM")
    ap.add_argument("--single-antenna-sampling", default=-1,
                    help="lofstatcal single_antenna_sampling (-1: every antenna its own EEP)")
    ap.add_argument("--processes", type=int, default=1,
                    help="parallel workers; each builds/loads its own interpolators (memory!)")
    ap.add_argument("--conjugate", action=argparse.BooleanOptionalAction, default=True,
                    help="conjugate like xst2ms.py does by default (use --no-conjugate to match an MS made with it)")
    ap.add_argument("--cm-eep-dir", default=None,
                    help="EEP directory of the common mode (make_vcm_eeps.py output): also write the common-mode "
                         "columns <COL>_CE, <COL>_EC, <COL>_CC for every output column")
    ap.add_argument("--cm-only", action="store_true",
                    help="with --cm-eep-dir: write only the common-mode columns, not the normal (EE) ones")
    args = ap.parse_args()
    if args.cm_eep_dir:
        if args.no_eeps or args.model_source != "EEP":
            raise SystemExit("--cm-eep-dir needs --model-source EEP (and EEPs switched on)")
        if not os.path.isdir(args.cm_eep_dir):
            raise SystemExit(f"--cm-eep-dir: no such directory {args.cm_eep_dir}")
        args.cm_eep_dir = os.path.realpath(args.cm_eep_dir)
    elif args.cm_only:
        raise SystemExit("--cm-only needs --cm-eep-dir")

    from lofstatcal.configuration.calibration_config import generate_default_calibration_configuration
    from lofstatcal.misc.stations import get_station_baselines, get_station_earthlocation
    from lofstatcal.misc.freq_and_sb import frequency_from_subband

    split = lambda s: [x.strip() for x in s.split(",") if x.strip() and x.strip().upper() != "NONE"]
    config, unparsed = generate_default_calibration_configuration({
        "source_names": split(args.sources),
        "body_names": split(args.bodies),
        "model_source": args.model_source,
        "use_eeps": not args.no_eeps,
        "sky_nside": args.sky_nside,
        "use_diffuse_sky": not args.no_diffuse_sky,
        "single_antenna_sampling": args.single_antenna_sampling,
        "solar_flux_scaling": SFU_TO_JY,                                   # lofstatcal's Sun is in SFU
        "object_elevation_cutoff": args.elevation_cutoff,                  # same horizon for sources and
        "diffuse_sky_elevation_cutoff": args.elevation_cutoff,             # diffuse sky (see docstring)
    })

    # ---- output columns: component name -> column
    colmap = {}
    for item in split(args.split_columns):
        if "=" not in item:
            raise SystemExit(f"--split-columns: expected component=COLUMN, got {item!r}")
        comp, col = (x.strip() for x in item.split("=", 1))
        colmap[comp] = col
    if colmap:
        known = set(config["source_names"]) | {b.upper() for b in config["body_names"]} | {"SKY"}
        unknown = [c for c in colmap if c not in known and c.upper() not in known]
        if unknown:
            raise SystemExit(f"--split-columns: {unknown} are not modelled components ({sorted(known)})")
        if "SKY" not in colmap:
            raise SystemExit("--split-columns needs a SKY=COLUMN entry (diffuse sky and unmapped components)")
        if "SKY" in colmap and args.no_diffuse_sky:
            print("note: --no-diffuse-sky, so the SKY column only holds unmapped compact components (if any)")
    total_column = args.column if args.column else (None if colmap else "MODEL_DATA")
    base_columns = list(dict.fromkeys(list(colmap.values()) + ([total_column] if total_column else [])))
    CM_TERMS = ("CE", "EC", "CC")
    cm_columns = [f"{col}_{t}" for col in base_columns for t in CM_TERMS] if args.cm_eep_dir else []
    out_columns = ([] if args.cm_only else base_columns) + cm_columns

    ms = ct.table(args.ms, readonly=False, ack=False)
    ant = ct.table(args.ms + "/ANTENNA", ack=False)
    nant = ant.nrows()
    station = (args.station or ant.getcell("STATION", 0)).upper()
    if station.endswith(args.antenna_set.upper()):                         # accept CS002LBA as well as CS002
        station = station[: -len(args.antenna_set)]
    field = f"{station}{args.antenna_set.upper()}"
    baselines = get_station_baselines(field)
    location = get_station_earthlocation(field)
    if baselines.shape[0] != nant:
        raise SystemExit(f"lofstatcal has {baselines.shape[0]} antennas for {field}, the MS has {nant}")
    spw = ct.table(args.ms + "/SPECTRAL_WINDOW", ack=False)
    ddesc = ct.table(args.ms + "/DATA_DESCRIPTION", ack=False).getcol("SPECTRAL_WINDOW_ID")
    def describe(col):
        return ("lofstatcal sky x EEP model" if col == total_column else
                "lofstatcal model of " + ", ".join(k for k, v in colmap.items() if v == col) + " x EEP")
    for col in out_columns:
        if col in cm_columns:
            base, term = col.rsplit("_", 1)
            ensure_column(ms, col, f"{describe(base)}, common-mode term {term} (predict_lfsm_ms.py)")
        else:
            ensure_column(ms, col, describe(col) + " (predict_lfsm_ms.py)")

    # ---- one lofstatcal input per (snapshot, channel with data)
    times = ms.getcol("TIME")
    dds = ms.getcol("DATA_DESC_ID")
    blocks, inputs, where = [], [], []
    for tval, dd in sorted(set(zip(times, dds))):
        rows = np.where((times == tval) & (dds == dd))[0]
        r0, nrow = rows[0], rows[-1] - rows[0] + 1
        assert nrow == len(rows), "rows of a block must be contiguous"
        flags = ms.getcol("FLAG", r0, nrow)
        chans = np.where(~flags.all(axis=(0, 2)))[0]
        row_ok = ~flags.all(axis=(1, 2))
        freqs = spw.getcell("CHAN_FREQ", int(ddesc[dd]))
        interval = float(ms.getcell("INTERVAL", r0))
        centre = mjd_seconds_to_datetime(tval)                              # MS TIME = snapshot centre
        ib = len(blocks)
        blocks.append((r0, nrow, row_ok, freqs))
        for c in chans:
            isub = int(round(freqs[c] / SB_WIDTH))
            f_sb = frequency_from_subband(isub, args.antenna_band)
            if abs(f_sb - freqs[c]) > 1.0:
                raise SystemExit(f"channel {freqs[c]} Hz is not subband {isub} ({f_sb} Hz) of band {args.antenna_band}")
            metadata = {
                "station_name": station,
                "antenna_set": args.antenna_set.upper(),
                "antenna_band": args.antenna_band,
                "antenna_subband": isub,
                "pointing": None,                                            # LBA: no beamformer pointing
                "timestamp": (centre - datetime.timedelta(seconds=interval / 2)).strftime("%Y-%m-%dT%H:%M:%S.%f"),
                "integration_interval": interval,
                "integration_centre": centre,
            }
            inputs.append({
                "isub": isub,
                "cube": np.zeros((nant, nant), dtype=np.complex64),
                "metadata": metadata,
                "baselines": baselines,
                "station_earthlocation": location,
                "calibration_configuration": config,
            })
            where.append((ib, c))

    print(f"{args.ms}: {field}, {len(blocks)} snapshots, {len(inputs)} channels to predict; "
          f"model_source={config['model_source'] if config['use_eeps'] else 'none'}, "
          f"diffuse={config['use_diffuse_sky']} (nside {config['sky_nside']}), "
          f"sources={config['source_names']}, bodies={config['body_names']}, "
          f"elevation cutoff {args.elevation_cutoff} deg")
    print("output: " + ", ".join([f"{k} -> {v}" for k, v in colmap.items()] +
                                 ([f"sum -> {total_column}"] if total_column else [])))
    if args.cm_eep_dir:
        print(f"common mode: EEPs from {args.cm_eep_dir}; writing "
              + ", ".join(out_columns) + (" (--cm-only)" if args.cm_only else ""))
    if config["use_eeps"] and args.model_source == "EEP":
        # build the interpolator caches once here, so parallel workers do not build them at the same time
        # (a new EEP set, e.g. from make_vcm_eeps.py, has no cache yet)
        fpred = np.array([blocks[ib][3][c] for ib, c in where]) / 1e6
        for path in (None, args.cm_eep_dir) if args.cm_eep_dir else (None,):
            interp = make_interpolator(config, field, path)
            lo, hi = interp.freq_limits
            print(f"  EEP interpolator {interp.path_to_eeps}: {len(interp.eep_files)} files, "
                  f"{lo:.1f}-{hi:.1f} MHz, cache {interp.cache_dir}, "
                  f"{interp.bytes_per_interp / 1e9:.1f} GB per loaded frequency block and process")
            if len(fpred) and (fpred.min() < lo or fpred.max() > hi):
                raise SystemExit(f"channels {fpred.min():.2f}-{fpred.max():.2f} MHz are outside the EEPs of {path or 'EEP_DIR'}")
            interp.unload_all()
            del interp

    # ---- lofstatcal model (its own tqdm progress bars)
    if args.processes > 1:
        import joblib
        chunks = [list(range(i, len(inputs), args.processes)) for i in range(args.processes)]
        # max_nbytes=None: no memory-mapping of arguments into /dev/shm (small in containers -> SIGBUS)
        parts = joblib.Parallel(n_jobs=args.processes, max_nbytes=None)(
            joblib.delayed(run_worker)(config, [inputs[k] for k in idx], i + 2, args.cm_eep_dir)
            for i, idx in enumerate(chunks))
        results = [None] * len(inputs)
        for idx, part in zip(chunks, parts):
            for k, r in zip(idx, part):
                results[k] = r
    else:
        results = run_worker(config, inputs, 2, args.cm_eep_dir)

    # ---- units, MS convention, write
    pixel_area = None
    if config["use_diffuse_sky"]:
        import healpy
        pixel_area = healpy.nside2pixarea(config["sky_nside"], degrees=True)
    a1_all = ms.getcol("ANTENNA1")
    a2_all = ms.getcol("ANTENNA2")
    uvw_w = ms.getcol("UVW")[:, 2]

    def column_of(comp):
        if comp in colmap:
            return colmap[comp]
        if comp.upper() in colmap:
            return colmap[comp.upper()]
        return colmap["SKY"]

    by_block = {}
    for (ib, c), res in zip(where, results):
        by_block.setdefault(ib, []).append((c, res))
    seen = {}                                                                # component -> number of channels
    for ib, (r0, nrow, row_ok, freqs) in enumerate(blocks):
        out = {col: np.zeros((nrow, len(freqs), 4), dtype=np.complex64) for col in out_columns}
        a1 = a1_all[r0:r0 + nrow][row_ok]
        a2 = a2_all[r0:r0 + nrow][row_ok]
        for c, res in by_block.get(ib, []):
            f = freqs[c]
            # lofstatcal: Kelvin per pixel (diffuse sky on) or Jy (off), flux split over the two pols
            scale = 2.0 * (jy_per_kelvin(pixel_area, f / 1e6) if pixel_area else 1.0)
            rot = np.exp(2j * np.pi * uvw_w[r0:r0 + nrow][row_ok] * f / C_LIGHT)[:, None]   # as xst2ms

            def to_ms(v):                                                     # (nrow_ok, 2, 2) raw -> MS rows
                v = scale * v.reshape(-1, 4) * rot                            # XX, XY, YX, YY
                return np.conj(v) if args.conjugate else v

            def add(col, v):
                if col in out:
                    out[col][row_ok, c] += v

            for comp, R in res["model_vis_sources"].items():                 # R: (nant, nant, 2, 2), raw convention
                seen[comp] = seen.get(comp, 0) + 1
                terms = {"": R[a1, a2]}
                if args.cm_eep_dir:
                    CE, CC = res["cm_terms"][comp]
                    terms["_CE"] = CE[a1, a2]
                    terms["_EC"] = np.conj(CE[a2, a1]).transpose(0, 2, 1)     # <e_p m_q*> = conj(<m_q e_p*>)^T
                    terms["_CC"] = CC[a1, a2]
                for suffix, R_t in terms.items():
                    v = to_ms(R_t)
                    if colmap:
                        add(column_of(comp) + suffix, v)
                    if total_column:
                        add(total_column + suffix, v)
        for col in out_columns:
            ms.putcol(col, out[col], r0, nrow)
    ms.close()
    nch = len(where)
    for comp, n in sorted(seen.items()):
        print(f"  {comp}: in {n}/{nch} channels -> {column_of(comp) if colmap else total_column}")
    for comp in colmap:
        if comp != "SKY" and not any(k == comp or k.upper() == comp.upper() for k in seen):
            print(f"  WARNING: {comp} was never above {args.elevation_cutoff} deg: {colmap[comp]} is zero")
        elif comp != "SKY" and seen.get(comp, seen.get(comp.upper(), 0)) < nch:
            print(f"  note: {comp} is below {args.elevation_cutoff} deg for part of the observation "
                  f"(zero model there)")
    print("wrote " + ", ".join(out_columns))


if __name__ == "__main__":
    sys.exit(main())
