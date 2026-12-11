# lofarst_scripts

Tools to process LOFAR2.0 single-station XST (cross-correlation statistics) data with the standard interferometric tools DP3, WSClean and LoSoTo.

## Documentation

- [Investigation of the LBA element resonance](docs/lba_element_resonance.md): what these tools were developed for. The write-up for the LOFAR Beam workshop covers the data, the sky model, the calibration pipeline, the resonance fit, the results and the open questions.

## Main tools

### `xst2ms.py`: XST to Measurement Set

Converts a LOFAR2.0 XST statistics file (HDF5) into a Measurement Set.

```
python xst2ms.py XST.h5 OUT.ms [--fmin 30] [--fmax 67] [--ra DEG --dec DEG] [--time-offset 0] [--layout single|spw] [--no-conjugate]
```

- **Antennas:** each antenna (dipole pair) becomes an MS antenna and each pair of antennas a baseline, autocorrelations included.
- **Timing:** the XST sweep measures every subband once, at its own 10 s timestamp. With `--layout single` (default) there is one spectral window with all channels, and each timestamp holds data only in its own channels; DP3 and EveryBeam need this. `--layout spw` writes one spectral window per timestamp, which is more compact and works with WSClean only.
- **Phase centre:** the raw, zenith-referenced visibilities are phase-rotated to one fixed J2000 phase centre, by default the zenith at the middle of the sweep, and the UVWs are computed for it.
- **Sign convention:** the visibilities are complex-conjugated by default, so that WSClean images the sky correctly. `--no-conjugate` keeps the raw XST sign.
- **Weights:** `WEIGHT_SPECTRUM` comes from the autocorrelations via the radiometer equation. Visibilities with a non-positive autocorrelation are flagged.
- **EveryBeam:** the MS is marked as AARTFAAC data (`TELESCOPE_NAME = AARTFAAC`, antenna type LBA), so EveryBeam treats every antenna as one LBA dipole.

Requires numpy, h5py, python-casacore and astropy.

### `predict_lfsm_ms.py`: sky-model prediction with embedded element patterns

Predicts the model visibilities for an MS made with `xst2ms.py`, using the sky and antenna model of [lofar_station_calibration](https://git.astron.nl/mckenna/lofar_station_calibration) (lofstatcal) by David McKenna.

```
python predict_lfsm_ms.py MS [--split-columns ...] [--column MODEL_DATA_SUM] [--model-source EEP]
                             [--sources "Cas A,Cyg A"] [--bodies SUN] [--sky-nside 64]
                             [--elevation-cutoff 5] [--processes 1] [--no-conjugate]
```

- **Sky model:** the diffuse sky from the LWA Low Frequency Sky Model (pygdsm), plus Cas A and Cyg A (default) and the Sun as separate sources.
- **Antenna model:** the per-antenna LOBES embedded element patterns (EEPs) are applied to every sky pixel and source (`--model-source EEP`, default). Other lofstatcal models can be chosen, e.g. `EB_LOBES` or `EB_HAMAKER`.
- **Output columns:** by default one column per sky component, for direction-dependent solves: `MODEL_CASA`, `MODEL_CYGA` and `MODEL_SKY`. The diffuse sky has the compact sources cut out, so each part of the sky is in exactly one column; unmapped components such as the Sun go into `MODEL_SKY`. `--column NAME` also writes the sum of all components; `--split-columns NONE` writes only the sum.
- **Conventions:** the model goes through the same phase rotation and conjugation as the data in `xst2ms.py`. Use `--no-conjugate` if the MS was made with `--no-conjugate`.
- **Memory:** about 3 GB per process at `--sky-nside 64`.

Requires lofstatcal (with its EEP files and interpolator cache set up) and python-casacore.

**Common mode** (`--cm-eep-dir DIR`): models each dipole output as `v = e + c m`, where `e` is the differential-mode response (the normal EEPs), `m` the common mode of the dipole's two arms, and `c` the unknown fraction of the common mode the receiver passes on. For every output column `COL` it also writes `COL_CE` (⟨m_p e_q*⟩), `COL_EC` (⟨e_p m_q*⟩) and `COL_CC` (⟨m_p m_q*⟩), so that `V = EE + c_p CE + conj(c_q) EC + c_p conj(c_q) CC`. `--cm-only` writes only these three columns per component.

### `make_vcm_eeps.py`: common-mode EEPs

```
python make_vcm_eeps.py LOFAR_LBA_EEP/CS002 LOFAR_LBA_EEP_VCM [--mode common] [--inner keep|zero]
```

Computes the common-mode patterns from the single-ended simulation data in the EEP files (`Voc_se`, `Zant_se`, `Zlna_se`; Arts et al. 2021, appendix), and writes them in the same `.mat` format, so lofstatcal loads them unchanged. Every arm is terminated with the single-ended LNA impedance. As a check, the script recomputes the differential mode and compares it with `Vdiff_pol1/2`: they agree to 3–7% for the outer 72 antennas of CS002, but not for the inner 24 (antennas 0–23).

Every arm is loaded with `Zlna_se`, which fixes the LNA's common-mode input impedance to `Zlna_se/2`. With `--zc-r OHM --zc-c PF` (series, or `--zc-topology parallel`) the common-mode load is set separately while the differential input impedance stays `2·Zlna_se`; export both modes (`--mode common` and `--mode differential`) with the same values and use them together.

### `scan_cm_load.py`: scan the LNA's common-mode input impedance

```
python scan_cm_load.py LOFAR_LBA_EEP/CS002 [--freqs 50-75] [--fit-range 52-72] [--data-fit resonance_fit_basic.txt]
                       [--r-grid 0.5,500,25] [--c-grid 5,300,25] [--step 0.1] [--nproc 8] [--validate]
```

Scans `Z_c = R_c + 1/(jωC_c)` and compares the simulated common-mode resonance, `sqrt(P_cm/P_diff)` averaged over the sky and the outer antennas, with the resonance in the data: a Lorentzian with `--nu0`/`--gamma`, or the median fitted resonance from a RESONANCE fit file (`--data-fit`). Z, `Zlna_se` and the sky-averaged pattern products vary smoothly with frequency, so they are spline-interpolated from the 1 MHz samples to `--step` (check with `--validate`). Writes `scan_cm_load.{txt,npz,png}`; the first line of the table is the simulation's own load.

### `fit_cm_coupling.py`: fit the common-mode coupling

```
python fit_cm_coupling.py MS [--data-column DATA] [--model MODEL_DATA_SUM_SCALED] [--c-mode pol|dipole|global]
                             [--exclude-antennas 0-23] [--fit-range 55-70] [--out-column CORRECTED_DATA_CM]
```

Per channel, fits diagonal gains `g` (the bandpass) and the coupling `c` together, using all four correlations: `V = g_p conj(g_q) [EE + c_p CE + conj(c_q) EC + c_p conj(c_q) CC]`. It first solves the gains alone, then gains and `c`, and reports the residual for both. `c` is fitted per polarisation (default), per dipole, or as one value; excluded antennas keep `c = 0`. Writes `cm_coupling.{txt,npz,png}` and `OUT_COLUMN = V / (g_p conj(g_q)) − common-mode model`. In `calibrate_xst.py` these are steps 18–23 (`--cm-eep-dir`, or `$EEP_CM_DIR`).

## Other scripts

- `calibrate_xst.py`: the full calibration pipeline for one MS, from prediction and scintillation correction to bandpass, full-Jones and resonance fits, verification and Stokes V statistics, and (steps 18–23) the common-mode fit. See the [documentation](docs/lba_element_resonance.md#calibration-experiment).
- `parsets/`: the DP3 and LoSoTo parsets used by the pipeline.
- `fracpol_images.py`, `vstats.py`, `plot_resonance.py`, `plot_verify.py`: helpers for the pipeline's V/I images, Stokes V statistics and diagnostic plots.

The resonance fit uses the `RESONANCE` operation in a modified LoSoTo.

## nearfield_rfi.py — near-field RFI as an extra DDECal direction

For a compact emitter close to the station (e.g. the PL610 comb source). The
model is a spherical wave, consistent with the xst2ms phase-rotation and
conjugation conventions; per-channel 2x2 source coherency is fitted to the data.

    nearfield_rfi.py locate   X.MS --channels 120-305 --prefix rfi      # -> rfi.json, rfi.png
    nearfield_rfi.py predict  X.MS --pos rfi.json                       # -> MODEL_RFI
    DP3 ... ddecal.modeldatacolumns=[MODEL_DATA_SUM,MODEL_RFI] ddecal.mode=diagonal ddecal.nchan=1
    nearfield_rfi.py subtract X.MS --h5parm rfi_dd.h5 --pos rfi.json    # -> DATA_RFISUB (only located channels)

## corrupt_sum_models.py — sum of DDECal-corrupted model columns

    corrupt_sum_models.py X.MS --h5parm rfi_dd.h5 --columns MODEL_DATA_SUM MODEL_RFI --out-column MODEL_AMPSUM

OUT = sum_d G^d M^d G^dH with the amplitude solutions of each direction (phases only with --with-phases).
