# Quantum-to-Clonal Phase Boundaries of Cosmic and Spaceflight Mutation Dynamics

**Author:** Nahuel Aquiles Garcia (Independent Researcher)  
**Repository:** [https://github.com/nahuelaquiles/spaceflight-quantum-somatic-evolution](https://github.com/nahuelaquiles/spaceflight-quantum-somatic-evolution)  
**Prior Baseline Article:** Garcia, N. A. *DNA as a quantum system in evolution*. *PLOS ONE* **21**(3), e0344520 (2026). DOI: [10.1371/journal.pone.0344520](https://doi.org/10.1371/journal.pone.0344520)

---

## Overview

This repository contains the complete, deterministic computational pipeline, curated data tables, vector/raster figures, and LaTeX manuscript for **"Quantum-to-clonal phase boundaries of cosmic and spaceflight mutation dynamics."**

The study corroborates the overarching hypothesis that cosmic and spaceflight physical environments genuinely couple to biological timekeeping, somatic hematopoietic aging, and deep-time evolution—while establishing the exact quantitative phase boundaries that separate physically active channels from scale-mismatched artifacts:

1. **Open-Quantum & Antioxidant Boundary (Module 1):**
   - Verifies closed-shell B-DNA Davies–GKSL thermal detailed-balance invariance ($e^{-\Delta_{\text{ST}}/k_B T} = 1.339 \times 10^{-57}$; 3-fold degenerate triplet occupation $P_T = 4.017 \times 10^{-57}$) and rules out rapid-relaxation open-shell channels (Fe–S clusters, radiolytic DNA $\text{G}^{\bullet+}$, free aqueous $\text{O}_2^{\bullet-}$; $|\text{MFE}| \le 6.15 \times 10^{-9}\%$).
   - Demonstrates spin-coherent magnetosensitivity in light-atom organic radical pairs ($[\text{FAD}^{\bullet-}\cdots\text{TrpH}^{\bullet+}]$ and $[\text{SQ}^{\bullet-}\cdots\text{Asc}^{\bullet-}]$; $+5.09\%$ to $+22.40\%$) **strictly bounded by 3D glutathione/peroxiredoxin reaction–diffusion buffering** ($0.0017\%$ of basal $\mathrm{H_2O_2}$ at $1\,\mu\text{m}$; $r_{\text{crit}} = 4.24\text{ nm}$ simulation log-grid / $4.39\text{ nm}$ exact continuous root).
   - Quantifies deterministic replicative $3'$-OH proton-coupled phosphoryl transfer (Eckart $\kappa_H = 1.62\text{--}3.75$; $1.32\times$ strain gain at $\Delta R_{\text{DA}} = 0.05\,\text{\AA}$) anchored by conserved proximal basic minor-groove contacts ($10/10$ proximal vs.\ $0/10$ distal across 5 RCSB PDB polymerase complexes: `3NCI`, `3IAY`, `6TNY`, `1LV5`, `2HQA`).
2. **Astrodynamics, Microdosimetry & Circadian Gating (Module 2):**
   - Proves single-nucleus Poisson track discreteness in LEO ($99.19\%$ zero-hit orbits; mean waiting times $7.97\text{ d}$ for protons, $65.5\text{ yr}$ for HZE ions) and exact ISS relativistic proper-time drift ($-24.44\,\mu\text{s/d}$).
   - Integrates 15 days of live NASA ISS J2000 OEM ephemeris ($5,404$ vectors, $424.68\text{ km}$) against the IGRF-13 eccentric dipole, revealing dual-contour South Atlantic Anomaly (SAA) bursts ($6.13$ core passes/day) that intersect endogenous 24-h circadian DNA-repair rhythms to modulate quadratic chromosomal misrepair ($B^2$) by **$5.3\%\text{--}15.7\%$**, alongside $28.1$-day Bartels solar-wind Parker modulation in NASA OMNI2 telemetry ($p_{\text{Fourier}} = 0.027$, $p_{\text{CircShift}} = 0.018$).
3. **Somatic Hematopoietic Timescale Bifurcation & Multi-Omics Audits (Module 3):**
   - Simulates stochastic Moran LT-HSC stem-cell dynamics ($N_{\text{HSC}} = 10^5$, $\tau_{\text{div}} = 280\text{ d}$, $10^4$ trajectories/regime), proving why acute 3–17 d missions cannot trigger clonal sweeps whereas chronic multi-year exposures ($>100\text{--}750\text{ mSv}$) push pre-existing *TP53*/*DNMT3A*/*PPM1D* clones to $1.58\%\text{--}7.91\%$ VAF.
   - Audits nine public open-access spaceflight cohorts (Inspiration4 `OSD-569`/`570`/`571`, Axiom-1 `GSE276323`/`GSE276490`, Mars-520d `OSD-140`, JAXA cfRNA `OSD-530`, and strictly tissue-segregated R `DESeq2 1.38.3` on raw integer STAR counts for mouse soleus `OSD-104` vs.\ tibialis anterior `OSD-105`), documenting $70.6\%\text{--}95.8\%$ post-flight reversion and tissue-specific mechanical unloading.
4. **Evolutionary Drift-Barrier Phase Diagram & Powered Wet-Lab Design (Module 4):**
   - Maps 12 physical regimes onto a unified mutation-rate vs.\ drift-barrier phase diagram ($^{40}\text{K}$ floor, Kimura–Ohta barrier, AD 774/775 Miyake superflare coalescent collapse $\Delta\pi/\pi_0 \le 1.25 \times 10^{-5}$, and sustained Archean $3.8\text{ Ga}$ GCR selection).
   - Provides exact analytical statistical power calculations ($\alpha = 0.01$, $80\%$ power) showing why bulk adult duplex sequencing fails at $100\text{ mGy}$ ($54.96\text{ Tb}$ raw sequencing/arm), whereas **clonal CD34$^+$ HSPC CFU $30\times$ WGS** resolves space-relevant deletion and structural-variant spectra cleanly with $19\text{--}73$ colonies/arm.

---

## Repository Structure

```text
spaceflight-quantum-somatic-evolution/
├── manuscript.tex                         # Nature Communications LaTeX source
├── references.bib                         # Verified 38-entry BibTeX bibliography
├── manuscript.pdf                         # Compiled 20-page typeset manuscript
├── README.md                              # Reproducibility guide (this file)
├── requirements.txt                       # Pinned Python 3 dependencies
├── LICENSE                                # MIT License
├── scripts/
│   ├── 00_fetch_public_data.py            # Automated downloader for all public archives
│   ├── 01_open_quantum_spin_and_buffering.py
│   ├── 02_leo_astrodynamics_microdosimetry_circadian.py
│   ├── 03_somatic_moran_and_multiomics.py
│   ├── 03b_deseq2_segregated.R            # Native R DESeq2 (strictly segregated OSD-104/105)
│   ├── 04_unified_phase_and_power.py
│   ├── 05_generate_figures.py             # Generates all 6 multi-panel PNG (300 DPI) + SVG pairs
│   ├── 06_cross_audit_verify.py           # Cross-module summary audit
│   └── 07_audit_manuscript_numbers.py     # Independent first-principles math & manuscript verifier
├── data/                                  # 43 deterministic curated CSV/JSON tables
└── assets/                                # 6 publication figures (.png + .svg pairs)
```

---

## Quick-Start Full Reproduction

All stochastic simulations use fixed global seed `20261127` and reproduce bit-for-bit identically.

### 1. Environment Setup

**Python 3 (tested with Python 3.11+):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**R 4.2+ with Bioconductor (`DESeq2 1.38.3`, `edgeR 3.40.2`, `limma 3.54.1`):**
```r
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(c("DESeq2", "edgeR", "limma"))
```

### 2. Fetch Public Open-Access Source Datasets

```bash
python3 scripts/00_fetch_public_data.py
```

This downloads all required open-access files into `raw_data/` (ignored by git):
- **RCSB PDB mmCIF structures:** `3NCI`, `3IAY`, `6TNY`, `1LV5`, `2HQA`
- **Space Weather & Orbital Telemetry:** NASA ISS J2000 OEM, NASA SPDF OMNI2 (2021–2024), NOAA SWPC solar cycle indices, CelesTrak ISS TLE
- **NASA OSDR & NCBI GEO:** `OSD-569`, `OSD-570`, `OSD-571`, `OSD-530`, `OSD-104`, `OSD-105`, `OSD-140` (`E-GEOD-64950`), `GSE276323` (`OSD-943`), and `GSE276490` (`OSD-903`)

*(Note: Controlled-access datasets—dbGaP `phs001453`, raw `OSD-569` CHIP BAM/VCFs, `OSD-687` restricted FASTQs, Brojakowska et al. raw myeloid BAMs, and Axiom-2 methylation arrays—are explicitly excluded from primary computation.)*

### 3. Execute the Full Computational Pipeline

```bash
python3 scripts/01_open_quantum_spin_and_buffering.py
python3 scripts/02_leo_astrodynamics_microdosimetry_circadian.py
python3 scripts/03_somatic_moran_and_multiomics.py
Rscript scripts/03b_deseq2_segregated.R
python3 scripts/04_unified_phase_and_power.py
python3 scripts/05_generate_figures.py
python3 scripts/06_cross_audit_verify.py
python3 scripts/07_audit_manuscript_numbers.py
```

### 4. Compile the Manuscript PDF

```bash
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

---

## Attributions & License

- **Gene Identifier Mapping:** Mouse Ensembl-to-MGI resolution for `OSD-104` and `OSD-105` utilized [MyGene.info v3](https://mygene.info).
- **Public Archives:** NASA Open Science Data Repository (OSDR), NCBI Gene Expression Omnibus (GEO), RCSB Protein Data Bank (PDB), NASA Space Physics Data Facility (SPDF OMNI2), NASA ISS Trajectory Operations, and NOAA Space Weather Prediction Center (SWPC).
- **License:** Released under the [MIT License](LICENSE).
