# Spaceflight Quantum Tunneling, Circadian Microdosimetry, and Stem-Cell Selection

**Author:** Nahuel Aquiles Garcia (GECORP, Argentina; Department of Clinical Biochemistry, Aalborg University Hospital, Denmark)  
**Builds on:** Garcia, N. A. *DNA as a quantum system in evolution*. *PLOS ONE* **21**(3), e0344520 (2026). doi: `10.1371/journal.pone.0344520`

## Overview

This repository contains the complete, deterministic, end-to-end computational pipeline, curated output tables, publication figures, automated verification suite, LaTeX manuscript source, and standalone Supplementary Information source for:

> **Spaceflight quantum tunneling, circadian microdosimetry, and stem-cell selection couple cosmic physics to somatic aging and evolution**

Every theoretical calculation, open-quantum simulation, orbital ephemeris integration, stochastic long-term hematopoietic stem-cell (LT-HSC) branching model, native R `DESeq2` multi-omics audit, exact conditional Poisson power calculation, and figure is 100% reproducible from open public datasets (NASA OSDR, NCBI GEO, RCSB PDB, NASA ISS J2000 OEM, NASA SPDF OMNI2, NOAA SWPC, and MyGene.info v3) using pinned random seed `20261127`.

### Key Highlights (v2 Audit-Verified Release)
- **Module 1 (`scripts/01_open_quantum_spin_and_buffering.py`)**: Explicit $4\times 4$ Liouville-space Davies–GKSL detailed-balance check ($\Delta G = 0.386\text{ eV}$ tautomer & $\Delta_{\text{ST}} = 3.50\text{ eV}$ closed-shell B-DNA), exact Haberkorn SLE sweeps with probability conservation ($\le 7.3\times 10^{-12}$) and 6/12/24-node quadrature convergence, 3D antioxidant reaction-diffusion extinction with exact continuous bisection root ($r_{\text{crit}} = 4.39\text{ nm}$, $580$ sources needed for $1\%$ basal at $1\,\mu\text{m}$), primary adaptive Gauss–Kronrod Eckart $3'$-OH PCPT tunneling ($\kappa_H = 1.62\text{--}3.75$), and conformer-unpacked RCSB PDB polymerase audit explicitly separating ternary X-ray (`3NCI`, `3IAY`, `1LV5`: 10/10 proximal contacts), $3.2\,\text{\AA}$ cryo-EM (`6TNY`), and apo control (`2HQA`).
- **Module 2 (`scripts/02_leo_astrodynamics_microdosimetry_circadian.py`)**: Exact Poisson track-hit bounds (100% proton upper bound & 95%/5% proton/HZE partition), live 15-day NASA ISS J2000 OEM ephemeris with IGRF-13 eccentric-dipole Störmer $R_c$ ($46.46\text{ min}$, $6,535\times$) and exact per-step trapezoidal SAA integration, true UTC clock-aligned circadian DDR gating ODE for both primary entrained $\tau_{\text{circ}} = 24.0\text{ h}$ ($18.22\%$ quadratic $B^2$ modulation) and free-running $\tau_{\text{circ}} = 24.2\text{ h}$ sensitivity ($15.56\%$), plus explicit lag-1 AR(1) red-noise spectral significance ($V_{\text{sw}}$ Bartels 28.1-d $p = 0.036$) and detrended Fourier/circular-shift surrogate tests on NASA OMNI2 telemetry.
- **Module 3 (`scripts/03_somatic_moran_and_multiomics.py` & `scripts/03b_deseq2_segregated.R`)**: Unified $10^4$-trajectory Kendall branching + finite-$N$ Wright–Fisher LT-HSC simulations correcting the Brojakowska et al. (2022) R+3 cryopreservation chronology, conditional $s_{\text{flight}} \in [0.14, 0.65]$ sensitivity sweeps, Inspiration4 `OSD-569`/`570`/`571` audit (reporting both 23/24 opposite-sign and 16/24 net baseline-attenuated snRNA-seq pairs across 10 unique genes), `GSE276323`/`OSD-140` methylation variance decomposition, strictly tissue-segregated native R `DESeq2` on `OSD-104` (soleus) and `OSD-105` (TA), and a paired within-animal tissue $\times$ condition interaction test across the $N=12$ shared mice ($\Delta\Delta\log_2 R = +0.243$, $t_{10} = 3.088$, $p = 0.0115$; exact 924-assignment animal permutation $p = 0.00216$).
- **Module 4 (`scripts/04_unified_phase_and_power.py`)**: Miyake 774/775 CE coalescent dilution + Poisson Galton–Watson rare-lineage branching survival check, arithmetically exact separated sub-cellular physical constraints vs.\ dual-gate population phase diagram ($2 N_{\text{eff}} s_{\text{eff}}$ vs.\ realized kinetic gain $\Delta\ln K = s_{\text{eff}} T / \tau_{\text{gen}}$ with zero manual overrides), and exact two-sided conditional Poisson + approximate independent-CFU negative-binomial ($\phi = 0.25$) CD34$^+$ CFU power calculations ($n_{80} = 1, 22, 44, 80, 472$; NB: $2, 31, 54, 91, 675$) alongside bulk duplex sequencing (NanoSeq/CODEC) bounds.

## Directory Structure

```text
.
├── manuscript.tex                        # Nature Communications-formatted LaTeX manuscript
├── Supplementary_Information.tex         # Standalone Supplementary Notes 1–5 (Eqs. S1–S34, Supp. Tables 1–8)
├── references.bib                        # Verified primary BibTeX bibliography
├── requirements.txt                      # Pinned Python dependencies (including openpyxl)
├── assets/                               # All 6 publication figures (300 DPI PNG + vector SVG)
├── data/                                 # Curated CSV/JSON tables driving every figure & table
└── scripts/
    ├── 00_fetch_public_data.py           # Automated downloader for all required public data
    ├── 01_open_quantum_spin_and_buffering.py
    ├── 02_leo_astrodynamics_microdosimetry_circadian.py
    ├── 03_somatic_moran_and_multiomics.py
    ├── 03b_deseq2_segregated.R           # Native R DESeq2 + paired within-animal tissue interaction test
    ├── 04_unified_phase_and_power.py
    ├── 05_generate_figures.py            # Regenerates all 6 PNG + SVG figure pairs
    ├── 06_cross_audit_verify.py          # Cross-check summary verifier
    └── 07_audit_manuscript_numbers.py    # 91-check math, invariance, manuscript & Supplement audit
```

## Full Reproduction Instructions

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
For the native R `DESeq2` rodent muscle differential expression and interaction audit (`scripts/03b_deseq2_segregated.R`), install R ($\ge 4.2$) with Bioconductor `DESeq2` (`1.38.3` tested) and `jsonlite`.

### 2. Fetch Open Public Datasets
```bash
python3 scripts/00_fetch_public_data.py
```
This downloads all required open-access files into `raw_data/`, `pdb_structures/`, and `downloads/` (and exits non-zero if any required dataset fails to retrieve). Note that live NASA ISS J2000 OEM ephemerides update continuously; to reproduce the exact manuscript epoch (`2026-11-23T12:00:00Z`), archived track summaries are included in `data/`.

### 3. Run the Deterministic Pipeline & Independent Audit
```bash
python3 scripts/01_open_quantum_spin_and_buffering.py
python3 scripts/02_leo_astrodynamics_microdosimetry_circadian.py
python3 scripts/03_somatic_moran_and_multiomics.py
Rscript scripts/03b_deseq2_segregated.R
python3 scripts/04_unified_phase_and_power.py
python3 scripts/05_generate_figures.py
python3 scripts/07_audit_manuscript_numbers.py
```

### 4. Compile the Manuscript and Supplementary Information PDFs
```bash
pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex
pdflatex Supplementary_Information.tex && pdflatex Supplementary_Information.tex
```

## License

Code is released under the MIT License. All analyzed public datasets retain their original open-access terms from NASA OSDR, NCBI GEO, RCSB PDB, NASA SPDF OMNI2, and NOAA SWPC.
