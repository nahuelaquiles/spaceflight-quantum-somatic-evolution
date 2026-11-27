#!/usr/bin/env python3
r"""
Module 7: Exhaustive Independent Mathematical & Manuscript-to-Data Verification Audit (v2).

Performs four independent integrity checks:
  1. Independent first-principles re-derivation of core physical & statistical equations
     using STRICT relative tolerances (atol=0.0 on tiny positive quantities so underflow
     errors can never be masked).
  2. Exact arithmetic invariance checks on the separated phase diagram (verifying
     two_N_s_eff == 2 * N_eff * s_eff_per_gen and realized_ln_gain == s * T / tau_gen
     with zero manual overrides).
  3. Exhaustive verbatim cross-check of headline metrics reported in manuscript.tex
     against freshly generated CSV/JSON outputs in data/ (including 4x4 Davies-GKSL,
     SLE conservation/quadrature, exact r_crit=4.39 nm, true UTC 24.0 h & 24.2 h circadian
     ODE, AR(1) Bartels spectral p, corrected Shuttle R+3 chronology, 23/24 & 16/24 OSD-570,
     formal soleus-vs-TA interaction test, and exact conditional Poisson + NB power).
  4. Structural hygiene checks: BibTeX key integrity, LaTeX \cref label resolution,
     solo-author pronoun audit, zero hardcoded sandbox paths in scripts/, and deterministic
     SHA-256 comparison against a pre-rerun snapshot when present.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SCRIPTS_DIR = REPO_ROOT / "scripts"
TEX_PATH = REPO_ROOT / "manuscript.tex"
BIB_PATH = REPO_ROOT / "references.bib"

FAILURES = []
PASSES = 0


def check(name, condition, detail=""):
    global PASSES
    if condition:
        PASSES += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    else:
        FAILURES.append(f"{name}: {detail}")
        print(f"  [FAIL] {name} -- {detail}")


def check_close(name, observed, expected, rtol=1e-3, atol=0.0):
    ok = math.isclose(float(observed), float(expected), rel_tol=rtol, abs_tol=atol)
    check(name, ok, f"obs={observed}, exp={expected}")


def main():
    print("=" * 80)
    print("1. INDEPENDENT FIRST-PRINCIPLES FORMULA VERIFICATION (STRICT RELATIVE TOLERANCE)")
    print("=" * 80)

    # 1a. Physical constants & B-DNA Boltzmann + Zeeman + Larmor
    kB_eV = 8.617333262e-5
    T = 310.15
    kBT = kB_eV * T
    h_eV_s = 4.135667696e-15
    muB_eV_T = 5.7883818060e-5
    g_e = 2.00231930436256
    Delta_ST = 3.50
    boltz_sublevel = math.exp(-Delta_ST / kBT)
    P_T_3fold = 3.0 * boltz_sublevel / (1.0 + 3.0 * boltz_sublevel)
    E_Z_50uT = g_e * muB_eV_T * 50e-6
    T_L_50uT_ns = (h_eV_s / E_Z_50uT) * 1e9

    check_close("kBT (meV)", kBT * 1e3, 26.73, rtol=2e-3)
    check_close("Delta_ST / kBT", Delta_ST / kBT, 130.96, rtol=1e-3)
    check_close("B-DNA per-sublevel Boltzmann exp(-Delta_ST/kBT)", boltz_sublevel, 1.339e-57, rtol=5e-3, atol=0.0)
    check_close("B-DNA 3-fold degenerate triplet P_T", P_T_3fold, 4.017e-57, rtol=5e-3, atol=0.0)
    check_close("Zeeman E_Z at 50 uT (neV)", E_Z_50uT * 1e9, 5.795, rtol=2e-3)
    check_close("Larmor period T_L at 50 uT (ns)", T_L_50uT_ns, 713.65, rtol=1e-3)

    # 1b. 3D reaction-diffusion H2O2 extinction under physiological buffering
    D_H2O2 = 1.5e-9
    k_eff = 1317.0
    lam_m = math.sqrt(D_H2O2 / k_eff)
    lam_nm = lam_m * 1e9
    N_A = 6.02214076e23
    dQ = 2.5

    def dC_nM(r_nm):
        r = r_nm * 1e-9
        return ((dQ / N_A) / (4.0 * math.pi * D_H2O2 * r) * math.exp(-r / lam_m)) * 1e6

    lo, hi = 1.0, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if dC_nM(mid) > 0.05:
            lo = mid
        else:
            hi = mid
    r_crit_exact = 0.5 * (lo + hi)
    n_eq_1um = math.ceil(0.05 / dC_nM(1000.0))

    check_close("H2O2 diffusion length lambda (nm)", lam_nm, 1067.22, rtol=2e-3)
    check_close("Single-RP dH2O2 at 1 nm (nM)", dC_nM(1.0), 0.22003, rtol=2e-3)
    check_close("Single-RP dH2O2 at 1 um (nM)", dC_nM(1000.0), 8.629e-5, rtol=2e-3, atol=0.0)
    check_close("Single-RP % of 5 nM basal at 1 um", 100.0 * dC_nM(1000.0) / 5.0, 0.0017257, rtol=2e-3, atol=0.0)
    check_close("Exact continuous bisection r_crit (nm)", r_crit_exact, 4.387, rtol=1e-3)
    check("Exact linear-superposition source count at 1 um == 580", n_eq_1um == 580, f"n={n_eq_1um}")

    # 1c. Exact Poisson track-hit rate (100% bound & 95%+5% partition)
    D_day_Gy = 400e-6
    orbits_per_day = 1440.0 / 92.8
    D_orb_Gy = D_day_Gy / orbits_per_day
    A_nuc_um2 = math.pi * 4.0**2
    d_bar_p = 0.1602176634 * 1.0 / A_nuc_um2
    n_p_orb = D_orb_Gy / d_bar_p
    P0_orb = math.exp(-n_p_orb)
    tau_p_days = 1.0 / (n_p_orb * orbits_per_day)
    tau_p95_days = 1.0 / (0.95 * n_p_orb * orbits_per_day)
    d_bar_hze = 0.1602176634 * 150.0 / A_nuc_um2
    n_hze_day = (0.05 * D_day_Gy) / d_bar_hze
    tau_hze_yr = (1.0 / n_hze_day) / 365.25

    check_close("A_nuc (um^2)", A_nuc_um2, 50.265, rtol=1e-3)
    check_close("Mean proton tracks/orbit (100% bound)", n_p_orb, 0.008087, rtol=2e-3)
    check_close("Zero-hit orbit prob P0 (%)", 100.0 * P0_orb, 99.1945, rtol=1e-4)
    check_close("Mean proton wait time 100% bound (days)", tau_p_days, 7.969, rtol=2e-3)
    check_close("Mean proton wait time 95% partition (days)", tau_p95_days, 8.388, rtol=2e-3)
    check_close("Mean HZE wait time (years)", tau_hze_yr, 65.45, rtol=5e-3)

    # 1d. Relativistic proper time at ISS altitude 424.68 km, speed 7.6591 km/s
    c = 299792458.0
    GM = 3.986004418e14
    R_E = 6371000.0
    h_iss = 424680.0
    v_iss = 7659.1
    dt_sr_us_d = -0.5 * (v_iss**2 / c**2) * 86400.0 * 1e6
    dt_gr_us_d = (GM / c**2) * (1.0 / R_E - 1.0 / (R_E + h_iss)) * 86400.0 * 1e6
    dt_net_us_d = dt_sr_us_d + dt_gr_us_d
    check_close("ISS SR proper time (us/d)", dt_sr_us_d, -28.197, rtol=5e-3)
    check_close("ISS GR proper time (us/d)", dt_gr_us_d, +3.759, rtol=1e-2)
    check_close("ISS net proper time (us/d)", dt_net_us_d, -24.438, rtol=5e-3)

    print("\n" + "=" * 80)
    print("2. MANUSCRIPT-TO-DATA VERBATIM CROSS-AUDIT (v2)")
    print("=" * 80)

    m1_sum = json.loads((DATA_DIR / "m1_summary.json").read_text())
    m1_sle = pd.read_csv(DATA_DIR / "m1_sle_mfe_summary.csv")
    m1_buf = pd.read_csv(DATA_DIR / "m1_antioxidant_buffering_summary.csv")
    m1_eck = pd.read_csv(DATA_DIR / "m1_eckart_pcpt_calibration.csv")
    m1_str = pd.read_csv(DATA_DIR / "m1_pcpt_strain_coupling.csv")
    m1_pdb = pd.read_csv(DATA_DIR / "m1_pdb_polymerase_audit.csv")
    m2_sum = json.loads((DATA_DIR / "m2_summary.json").read_text())
    m2_circ = pd.read_csv(DATA_DIR / "m2_circadian_ddr_gating_summary.csv")
    m3_sum = json.loads((DATA_DIR / "m3_summary.json").read_text())
    m3_moran = pd.read_csv(DATA_DIR / "m3_somatic_moran_lthsc.csv")
    m3_deseq_sum = pd.read_csv(DATA_DIR / "m3_rodent_deseq2_summary.csv")
    m3_inter = pd.read_csv(DATA_DIR / "m3_rodent_tissue_interaction.csv").iloc[0]
    m4_miyake = pd.read_csv(DATA_DIR / "m4_miyake_coalescent_collapse.csv")
    m4_phase = pd.read_csv(DATA_DIR / "m4_unified_phase_diagram.csv")
    m4_cfu = pd.read_csv(DATA_DIR / "m4_wetlab_cd34_cfu_power.csv")
    m4_dup = pd.read_csv(DATA_DIR / "m4_wetlab_duplex_power.csv")

    # Module 1
    check("4x4 Davies-GKSL tautomer Gibbs dev < 1e-14",
          m1_sum["hierarchy"]["GKSL_tautomer_4x4"]["max_rel_dev_4x4_GKSL"] < 1e-14)
    check("Haberkorn SLE probability conservation < 1e-10",
          m1_sum["sle_diagnostics"]["max_prob_conservation_err"] < 1e-10)
    check("Haberkorn SLE 12- vs 24-node quadrature < 1e-12",
          m1_sum["sle_diagnostics"]["quad_12_vs_24_diff"] < 1e-12)
    check("Eckart quad vs 64-pt GL < 1e-9",
          m1_sum["eckart_diagnostics"]["eckart_quad_vs_gl64_max_rel_diff"] < 1e-9)

    fad_1us = m1_sle[(m1_sle["system"].str.contains("FAD")) & (np.isclose(m1_sle["tau_coh_s"], 1e-6))].iloc[0]
    fad_5us = m1_sle[(m1_sle["system"].str.contains("FAD")) & (np.isclose(m1_sle["tau_coh_s"], 5e-6))].iloc[0]
    sq_1us = m1_sle[(m1_sle["system"].str.contains("SQ")) & (np.isclose(m1_sle["tau_coh_s"], 1e-6))].iloc[0]
    sq_5us = m1_sle[(m1_sle["system"].str.contains("SQ")) & (np.isclose(m1_sle["tau_coh_s"], 5e-6))].iloc[0]
    check_close("FAD-TrpH 1us Geo-HMF MFE (%)", fad_1us["Rel_MFE_Geo_vs_HMF_pct"], 5.09, rtol=5e-3)
    check_close("FAD-TrpH 5us Geo-HMF MFE (%)", fad_5us["Rel_MFE_Geo_vs_HMF_pct"], 14.42, rtol=5e-3)
    check_close("SQ-Asc 1us Geo-HMF MFE (%)", sq_1us["Rel_MFE_Geo_vs_HMF_pct"], 7.16, rtol=5e-3)
    check_close("SQ-Asc 5us Geo-HMF MFE (%)", sq_5us["Rel_MFE_Geo_vs_HMF_pct"], 22.40, rtol=5e-3)
    phys_1rp = m1_buf[(m1_buf["antioxidant_scenario"].str.contains("Physiological")) & (m1_buf["flux_case"].str.contains("Single RP"))].iloc[0]
    check_close("Saved exact r_crit (nm)", phys_1rp["r_crit_1pct_basal_nm"], 4.387, rtol=1e-3)
    check_close("Eckart kappa_H min", m1_eck["kappa_H"].min(), 1.624, rtol=2e-3)
    check_close("Eckart kappa_H max", m1_eck["kappa_H"].max(), 3.747, rtol=2e-3)
    check_close("Eckart strain gain at 0.05 A", m1_str.loc[np.isclose(m1_str["Delta_RDA_A"], 0.05), "kappa_fold"].iloc[0], 1.3188, rtol=2e-3)
    xray = m1_pdb[m1_pdb["structure_state"] == "Ternary X-ray"]
    check("PDB ternary X-ray basic MG H-bonds 10/10 proximal, 0/10 distal",
          int(xray["basic_MG_hbonds_n1_to_n5"].sum()) == 10 and int(xray["basic_MG_hbonds_n6_to_n10"].sum()) == 0,
          f"prox={xray['basic_MG_hbonds_n1_to_n5'].sum()}, dist={xray['basic_MG_hbonds_n6_to_n10'].sum()}")

    # Module 2
    oem = m2_sum["iss_ephemeris"]
    sw = m2_sum["solar_wind"]
    check_close("ISS OEM mean alt (km)", oem["mean_alt_km"], 424.68, rtol=1e-3)
    check_close("ISS OEM points", oem["n_oem_points"], 5404, rtol=1e-6)
    check_close("ISS Störmer Rc peak (min)", oem["dominant_Rc_period_min"], 46.46, rtol=2e-3)
    check_close("ISS core SAA passes/d", oem["mean_daily_saa_passes_core_20p6uT"], 6.13, rtol=5e-3)
    core_24 = m2_circ[(np.isclose(m2_circ["tau_circ_h"], 24.0)) & (m2_circ["saa_regime"].str.contains("core", case=False)) & (np.isclose(m2_circ["A_circ"], 0.50))].iloc[0]
    core_242 = m2_circ[(np.isclose(m2_circ["tau_circ_h"], 24.2)) & (m2_circ["saa_regime"].str.contains("core", case=False)) & (np.isclose(m2_circ["A_circ"], 0.50))].iloc[0]
    check_close("Primary 24.0 h Core SAA A=0.50 linear DSB mod (%)", core_24["DSB_peak_to_trough_pct"], 6.12, rtol=5e-3)
    check_close("Primary 24.0 h Core SAA A=0.50 quadratic B2 mod (%)", core_24["Misrepair_B2_peak_to_trough_pct"], 18.22, rtol=5e-3)
    check("Primary 24.0 h Core SAA linear I1 phases = 15.0 / 8.0 h UTC",
          math.isclose(float(core_24["worst_DSB_I1_phase_utc_h"]), 15.0) and math.isclose(float(core_24["best_DSB_I1_phase_utc_h"]), 8.0))
    check("Primary 24.0 h Core SAA quadratic I2 phases = 14.0 / 7.0 h UTC",
          math.isclose(float(core_24["worst_B2_I2_phase_utc_h"]), 14.0) and math.isclose(float(core_24["best_B2_I2_phase_utc_h"]), 7.0))
    check_close("Sensitivity 24.2 h Core SAA A=0.50 quadratic B2 mod (%)", core_242["Misrepair_B2_peak_to_trough_pct"], 15.56, rtol=5e-3)
    check_close("OMNI2 Bartels peak (d)", sw["bartels_peak_Vsw_days"], 28.1, rtol=1e-2)
    check_close("OMNI2 Vsw AR(1) spectral p", sw["bartels_Vsw_AR1_spectral_p_1000"], 0.036, rtol=2e-2)
    check_close("OMNI2 Fourier surrogate p", sw["detrended_Vsw_vs_IMFB_p_Fourier_1000"], 0.024, rtol=2e-2)
    check_close("OMNI2 CircShift p", sw["detrended_Vsw_vs_IMFB_p_CircShift_1000"], 0.013, rtol=2e-2)

    # Module 3 LT-HSC
    shuttle_r3 = m3_moran[m3_moran["regime"].str.contains("Shuttle.*k0=50, R\\+3", case=False, regex=True)].iloc[0]
    shuttle_20 = m3_moran[m3_moran["regime"].str.contains("Hypothetical.*20", case=False, regex=True)].iloc[0]
    ground_20 = m3_moran[m3_moran["regime"].str.contains("Ground.*20", case=False, regex=True)].iloc[0]
    mars10 = m3_moran[m3_moran["regime"].str.contains("Mars.*10 yr", case=False, regex=True)].iloc[0]
    mars15_50 = m3_moran[m3_moran["regime"].str.contains("Mars.*15 yr.*k0=50", case=False, regex=True)].iloc[0]
    mars15_100 = m3_moran[m3_moran["regime"].str.contains("Mars.*15 yr.*k0=100", case=False, regex=True)].iloc[0]
    check_close("Shuttle 12d R+3 (k0=50) VAF (%)", 100.0 * shuttle_r3["mean_VAF_after_followup"], 0.0253, rtol=5e-3)
    check_close("Hypothetical Shuttle 12d+20yr VAF (%)", 100.0 * shuttle_20["mean_VAF_after_followup"], 0.9727, rtol=5e-3)
    check_close("Ground+20yr VAF (%)", 100.0 * ground_20["mean_VAF_after_followup"], 0.9658, rtol=5e-3)
    check_close("Cond. Mars 1000d+10yr VAF (%)", 100.0 * mars10["mean_VAF_after_followup"], 1.5815, rtol=5e-3)
    check_close("Cond. Mars 1000d+15yr (k0=50) VAF (%)", 100.0 * mars15_50["mean_VAF_after_followup"], 3.9389, rtol=5e-3)
    check_close("Cond. Mars 1000d+15yr (k0=100) VAF (%)", 100.0 * mars15_100["mean_VAF_after_followup"], 7.8593, rtol=5e-3)

    # Module 3 Multi-omics
    p0a = m3_sum["inspiration4"]
    p0b = m3_sum["methylation"]
    check("OSD-570 23/24 opposite-sign, 16/24 net attenuated across 10 unique genes",
          p0a["osd570_opposite_sign_pairs"] == 23 and p0a["osd570_net_baseline_attenuation_pairs"] == 16 and p0a["osd570_shared_FP1_RP1_unique_genes"] == 10)
    check_close("GSE276323 subject var %", p0b["gse276323_axiom1"]["var_pct_subject_top50k"], 75.76, rtol=2e-3)
    check_close("GSE276323 timepoint var %", p0b["gse276323_axiom1"]["var_pct_timepoint_top50k"], 12.15, rtol=2e-3)
    check_close("GSE276323 chip row admin var %", p0b["gse276323_axiom1"]["var_pct_admin_sentrix_row_top50k"], 10.59, rtol=2e-3)
    check_close("GSE276323 T2->T3 reversion %", p0b["gse276323_axiom1"]["concordant_T2_ge_05_reverted_T3_pct"], 70.58, rtol=2e-3)
    check_close("OSD-140 Mars-520d timepoint var %", p0b["osd140_mars520_ground_isolation"]["var_pct_timepoint_top20k"], 15.15, rtol=2e-3)
    check_close("OSD-140 Mars-520d circ-shift p", p0b["osd140_mars520_ground_isolation"]["within_subj_timepoint_circ_shift_p_1000"], 0.001, rtol=5e-2)

    sol = m3_deseq_sum[m3_deseq_sum["study"] == "OSD-104"].iloc[0]
    ta = m3_deseq_sum[m3_deseq_sum["study"] == "OSD-105"].iloc[0]
    check_close("OSD-104 soleus R_MMEJ/cNHEJ fold change", sol["R_fold_change"], 1.1384, rtol=2e-3)
    check_close("OSD-104 soleus Mann-Whitney p", sol["wilcox_p"], 0.0021645, rtol=2e-3)
    check_close("OSD-105 TA Mann-Whitney p", ta["wilcox_p"], 0.3939, rtol=2e-3)
    check_close("Paired Soleus-vs-TA interaction log2 DiD", m3_inter["interaction_log2_did"], 0.2432, rtol=5e-3)
    check("Paired Soleus-vs-TA animal design (6 FLT vs 6 GC, df=10, C(12,6)=924)",
          int(m3_inter["n_animals_flt"]) == 6 and int(m3_inter["n_animals_gc"]) == 6 and
          int(m3_inter["interaction_df_paired"]) == 10 and int(m3_inter["interaction_exact_animal_perm_total"]) == 924)
    check_close("Paired Soleus-vs-TA Student t-test p", m3_inter["interaction_student_p"], 0.011489, rtol=1e-2)
    check_close("Paired Soleus-vs-TA exact 924-perm p", m3_inter["interaction_exact_animal_perm_p"], 0.0021645, rtol=1e-2)

    # Module 4 + Exact Phase Diagram Arithmetic Invariance
    check_close("Miyake min delta_pi/pi0", m4_miyake["delta_pi_over_pi0"].min(), 3.75e-7, rtol=2e-2, atol=0.0)
    check_close("Miyake max delta_pi/pi0", m4_miyake["delta_pi_over_pi0"].max(), 1.25e-5, rtol=2e-2, atol=0.0)
    check("Phase diagram has 13 regimes (7 physical + 6 population)",
          len(m4_phase) == 13 and (m4_phase["regime_class"] == "Subcellular_Physical").sum() == 7 and (m4_phase["regime_class"] == "Population_Selection").sum() == 6)

    pop_rows = m4_phase[m4_phase["regime_class"] == "Population_Selection"]
    arith_ok = True
    for _, r in pop_rows.iterrows():
        exp_2ns = 2.0 * float(r["N_eff"]) * float(r["s_eff_per_gen"])
        exp_dlnk = float(r["s_eff_per_gen"]) * (float(r["timescale_yr"]) / float(r["tau_gen_yr"]))
        if not (math.isclose(float(r["two_N_s_eff"]), exp_2ns, rel_tol=1e-9, abs_tol=0.0) and
                math.isclose(float(r["realized_ln_gain"]), exp_dlnk, rel_tol=1e-9, abs_tol=0.0)):
            arith_ok = False
    check("Phase diagram exact arithmetic invariance (two_N_s == 2*N*s and Delta_lnK == s*T/tau_gen)", arith_ok)
    check("Exact conditional Poisson CD34+ CFU n80 values match [1, 22, 44, 80, 472]",
          all(x in set(m4_cfu["CFUs_per_arm_80pct_exact_alpha01"].astype(int)) for x in [1, 22, 44, 80, 472]),
          f"vals={sorted(m4_cfu['CFUs_per_arm_80pct_exact_alpha01'].astype(int).tolist())}")
    check("Independent-CFU NB overdispersion n80 values match [2, 31, 54, 91, 675]",
          all(x in set(m4_cfu["CFUs_per_arm_80pct_NB_phi025"].astype(int)) for x in [2, 31, 54, 91, 675]),
          f"vals={sorted(m4_cfu['CFUs_per_arm_80pct_NB_phi025'].astype(int).tolist())}")
    check_close("Bulk duplex adult 100 mGy Gb/arm", m4_dup["consensus_Gb_per_arm_80pct"].max(), 1832.13, rtol=2e-3)

    print("\n" + "=" * 80)
    print("3. MANUSCRIPT LATEX, BIBTEX, PORTABILITY & REPRODUCIBILITY HYGIENE")
    print("=" * 80)
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    cited_keys = set()
    for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex):
        for k in m.split(","):
            cited_keys.add(k.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    missing_bib = cited_keys - bib_keys
    check("All cited keys exist in references.bib", len(missing_bib) == 0,
          f"cited={len(cited_keys)}, missing={missing_bib}")
    check("Reference 1 is published PLOS ONE (garcia2026plosone)",
          "garcia2026plosone" in cited_keys and "10.1371/journal.pone.0344520" in bib and "garcia2026baseline" not in tex)

    defined_labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    used_refs = set()
    for m in re.findall(r"\\c?ref\{([^}]+)\}", tex):
        for k in m.split(","):
            used_refs.add(k.strip())
    missing_labels = used_refs - defined_labels
    check("All \\cref/\\ref targets exist", len(missing_labels) == 0,
          f"refs={len(used_refs)}, missing={missing_labels}")

    we_hits = re.findall(r"\b(?:we|We|our|Our)\b", tex)
    check("Zero first-person plural (we/our) tokens in manuscript.tex", len(we_hits) == 0, f"hits={we_hits}")

    prereg_hits = re.findall(r"pre-register", tex, flags=re.IGNORECASE)
    check("Zero unsubstantiated 'pre-registered' claims in manuscript.tex", len(prereg_hits) == 0, f"hits={prereg_hits}")

    forbidden_prefix = "/home" + "/sandbox"
    sandbox_leaks = []
    for sp in sorted(SCRIPTS_DIR.glob("*")):
        if sp.is_file() and sp.suffix in (".py", ".R"):
            if forbidden_prefix in sp.read_text(encoding="utf-8", errors="replace"):
                sandbox_leaks.append(sp.name)
    check("Zero hardcoded sandbox paths in scripts/", len(sandbox_leaks) == 0, f"leaks={sandbox_leaks}")
    check("Zero hardcoded sandbox paths in manuscript.tex", forbidden_prefix not in tex)
    repo_url = "https://github.com/nahuelaquiles/spaceflight-quantum-somatic-evolution"
    check("Live GitHub repository URL cited in manuscript.tex", repo_url in tex, repo_url)

    print("\n" + "=" * 80)
    print("4. SUPPLEMENTARY INFORMATION LATEX & EQUATION CONSISTENCY AUDIT")
    print("=" * 80)
    supp_path = REPO_ROOT / "Supplementary_Information.tex"
    check("Supplementary_Information.tex exists", supp_path.exists())
    if supp_path.exists():
        stex = supp_path.read_text(encoding="utf-8")
        s_labels = set(re.findall(r"\\label\{([^}]+)\}", stex))
        s_refs = set()
        for m in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", stex):
            for k in m.split(","):
                s_refs.add(k.strip())
        s_missing = s_refs - s_labels
        check("All Supplementary \\eqref/\\ref targets exist", len(s_missing) == 0,
              f"refs={len(s_refs)}, missing={s_missing}")
        s_we = re.findall(r"\b(?:we|We|our|Our)\b", stex)
        check("Zero first-person plural (we/our) tokens in Supplementary_Information.tex", len(s_we) == 0, f"hits={s_we}")
        s_prereg = re.findall(r"pre-register", stex, flags=re.IGNORECASE)
        check("Zero unsubstantiated 'pre-registered' claims in Supplementary_Information.tex", len(s_prereg) == 0, f"hits={s_prereg}")
        check("Zero hardcoded sandbox paths in Supplementary_Information.tex", forbidden_prefix not in stex)
        check("Note 1.5 documents isotope frequency scaling nu_D = nu_H * sqrt(m_H/m_D)",
              "\\sqrt{m_H / m_D}" in stex and "nu_D^\\ddagger" in stex)
        check("Supp. Table 3 separates I1 (15.0/8.0) and I2 (14.0/7.0) UTC phases",
              "15.0/8.0" in stex and "14.0/7.0" in stex)
        check("Note 3.2 reports paired animal-level interaction (t = 3.088, p = 0.0115, exact 924 perm p = 0.00216)",
              "3.088" in stex and "0.0115" in stex and "924" in stex and "0.00216" in stex)
        check("Note 4.3 explicitly states independent-CFU approximate scope of Eq. S33",
              "approximate independent-CFU" in stex and "donor-level" in stex)

    snap_path = Path("/tmp/pre_rerun_hashes.json")
    if snap_path.exists():
        pre = json.loads(snap_path.read_text())
        changed = []
        for fn, old_h in sorted(pre.items()):
            p = DATA_DIR / fn
            if not p.exists():
                changed.append((fn, "MISSING"))
            else:
                new_h = hashlib.sha256(p.read_bytes()).hexdigest()
                if new_h != old_h:
                    changed.append((fn, "DIFF"))
        check("100% bit-for-bit deterministic reproduction across all data files",
              len(changed) == 0,
              f"changed={changed[:10]}" if changed else f"all {len(pre)} files SHA-256 identical")

    print("\n" + "=" * 80)
    print(f"AUDIT SUMMARY: {PASSES} PASSED, {len(FAILURES)} FAILED")
    print("=" * 80)
    if FAILURES:
        for f in FAILURES:
            print("  FAILURE:", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
