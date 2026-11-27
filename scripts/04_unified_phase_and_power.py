#!/usr/bin/env python3
"""
Module 4: Unified Multi-Scale Drift-Barrier Phase Diagram, Episodic Miyake 774/775 CE
Coalescent Collapse, and Prospective Wet-Lab Power Calculations (Clonal CD34+ HSPC CFU
30x WGS vs. Duplex-Sequencing Consensus-Depth Bounds & Fpg/OGG1/UDG/ddNTP SPRI Protocol).
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

SEED = 20261127
RNG = np.random.default_rng(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = REPO_ROOT / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# SECTION 1: EPISODIC MIYAKE 774/775 CE FLARE COALESCENT COLLAPSE (10,000 WF SIMS)
# ==============================================================================
def section_1_miyake_coalescent_collapse():
    """
    Model a 1-generation cosmic-ray radiation spike (Miyake 774/775 CE, ~100x transient
    annual GCR/SPE surface enhancement -> delta_mu / mu0 = 0.05 to 2.0 for 1 generation)
    in populations of varying Ne and generation time tau_g over 1,000 generations.
    Demonstrate quantitatively why a single-generation episodic mutation pulse collapses
    rapidly under neutral drift / coalescent mixing (unlike sustained Archean 50x GCR
    or chronic somatic stem-cell selection).
    """
    scenarios = [
        ("Bacteria (E. coli, Ne=1e8, 300 gen/yr)", 1e8, 300.0, 0.25),
        ("Yeast (S. cerevisiae, Ne=1e7, 200 gen/yr)", 1e7, 200.0, 0.25),
        ("Drosophila (Ne=1e6, 15 gen/yr)", 1e6, 15.0, 0.25),
        ("Human germline (Ne=1e4, 0.04 gen/yr)", 1e4, 0.04, 0.25),
        ("Conifer/Tree ring cohort (Ne=1e5, 0.02 gen/yr)", 1e5, 0.02, 0.25),
    ]
    # Exact analytical population-genetic dilution of a 1-year Miyake pulse:
    # Over a coalescent window T_coal = 2 * Ne generations (diploid) or 4 * Ne:
    # Pulse spans g_pulse = max(1, round(gen_per_yr * 1.0)) generations with fractional mutation excess eps_mu.
    # Fractional elevation in pairwise heterozygosity pi (or Watterson theta) integrated over 2*Ne generations:
    #   Delta_pi / pi0 = eps_mu * (1 - exp(-g_pulse / (2*Ne))) ~ eps_mu * g_pulse / (2*Ne)
    # Plus exact stochastic 10,000-replicate Wright-Fisher survival of a pulse-induced neutral vs. beneficial allele
    # (s_pulse = 0 neutral; s_pulse = 0.01 weakly beneficial during the 1-gen pulse, neutral thereafter).
    n_sim = 10_000
    rows = []
    for label, Ne, gen_per_yr, eps_mu in scenarios:
        g_pulse = max(1.0, gen_per_yr)
        delta_pi_frac = eps_mu * (1.0 - math.exp(-g_pulse / (2.0 * Ne)))
        # Exact neutral survival probability after t = 100 and t = 1000 generations (branching limit P_surv(t) ~ 2/t)
        # Verify by 10,000-replicate Poisson-offspring Galton-Watson / WF simulation for a 1-gen pulse mutant
        # (s_pulse = 0.05 in gen 1 only, then s = 0 for gens 2..1000)
        k_neutral = np.ones(n_sim, dtype=np.int64)
        k_pulsed = np.ones(n_sim, dtype=np.int64)
        # Gen 1: pulsed has mean 1.05 offspring, neutral has 1.00
        k_neutral = RNG.poisson(k_neutral * 1.0)
        k_pulsed = RNG.poisson(k_pulsed * 1.05)
        surv_10 = None
        surv_100 = None
        for g in range(2, 1001):
            alive_n = k_neutral > 0
            if np.any(alive_n):
                k_neutral[alive_n] = RNG.poisson(k_neutral[alive_n].astype(np.float64))
            alive_p = k_pulsed > 0
            if np.any(alive_p):
                k_pulsed[alive_p] = RNG.poisson(k_pulsed[alive_p].astype(np.float64))
            if g == 10:
                surv_10 = (float(np.mean(k_neutral > 0)), float(np.mean(k_pulsed > 0)))
            if g == 100:
                surv_100 = (float(np.mean(k_neutral > 0)), float(np.mean(k_pulsed > 0)))
        surv_1000 = (float(np.mean(k_neutral > 0)), float(np.mean(k_pulsed > 0)))

        # Time-averaged effective 2*Ne*s_eff over 2*Ne coalescent generations for a 1-gen s=0.05 pulse:
        # s_eff_bar = 0.05 * (g_pulse / (2*Ne)) => 2*Ne*s_eff_bar = 0.05 * g_pulse
        two_Ne_s_pulse_avg = 0.05 * g_pulse
        # Compare vs sustained Archean 50x GCR mutation-load shift (baseline manuscript: Delta_S ~ 10^-6 sustained)
        rows.append({
            "lineage": label,
            "Ne": Ne,
            "gen_per_yr": gen_per_yr,
            "pulse_generations": g_pulse,
            "pulse_eps_mu": eps_mu,
            "delta_pi_over_pi0": delta_pi_frac,
            "P_surv_neutral_10gen": round(surv_10[0], 4),
            "P_surv_pulsed_10gen": round(surv_10[1], 4),
            "P_surv_neutral_100gen": round(surv_100[0], 4),
            "P_surv_pulsed_100gen": round(surv_100[1], 4),
            "P_surv_neutral_1000gen": round(surv_1000[0], 5),
            "P_surv_pulsed_1000gen": round(surv_1000[1], 5),
            "fixation_prob_neutral": 1.0 / (2.0 * Ne),
            "coalescent_verdict": "Collapsed into neutral noise (Delta_pi/pi0 < 1e-4)" if delta_pi_frac < 1e-4 else "Transient pulse",
        })
    df_miy = pd.DataFrame(rows)
    df_miy.to_csv(OUT_DATA / "m4_miyake_coalescent_collapse.csv", index=False)
    return df_miy


# ==============================================================================
# SECTION 2: UNIFIED MULTI-SCALE DRIFT-BARRIER & ENERGY-COUPLED PHASE DIAGRAM
# ==============================================================================
def section_2_unified_phase_diagram():
    """
    Place all 12 physical/biological regimes across 20 orders of magnitude in
    (dose rate / energy coupling, effective population size Ne or N_HSC, Kimura-Ohta
    selection-drift parameter 2*N*s_eff, and ratio to endogenous 40K ionizing floor ~0.17 mSv/yr)
    into one unified, falsifiable phase table (integrating baseline Garcia 2026 nulls with new
    Module 1-3 somatic & quantum catalysis bounds).
    """
    # Endogenous human 40K ionizing floor: ~0.17 mSv/yr = 0.466 uSv/day (natural background total ~2.4 mSv/yr)
    D_40K_mSv_yr = 0.17

    regimes = [
        # (name, domain, dose_rate_mSv_yr, ratio_to_40K, timescale_yr, N_eff, s_eff_per_gen, two_N_s, physical_mechanism, classification, provenance)
        ("Closed-shell B-DNA Zeeman (50 uT)", "Sub-cellular (Null)", 0.0, 0.0, 1e-12, 1e5, 0.0, 0.0,
         "Delta_ST = 3.50 eV (131 kBT); Davies-GKSL Gibbs invariance = 1.98e-16",
         "Physically Forbidden (Thermal Null)", "Module 1 (New)"),
        ("Fe-S / G•+ / Cytosolic O2•- Radical Pair", "Sub-cellular (Null)", 0.0, 0.0, 1e-10, 1e5, 1e-11, 2e-6,
         "Spin-orbit relaxation 5 ps - 1 ns << T_L (714 ns); Rel MFE <= 6e-9%",
         "Physically Forbidden (Relaxation Null)", "Module 1 (New)"),
        ("Cytosolic Organic RP -> Nuclear ROS (1 um)", "Sub-cellular (Buffered Null)", 0.0, 0.0, 1e-5, 1e5, 1e-9, 2e-4,
         "5 mM GSH + 30 uM Prx extinguishes H2O2 to 0.0017% basal at 1 um (r_crit=4.24 nm)",
         "Kinetically Extinguished (Unless Chromatin-Bound)", "Module 1 Phase 0D (New)"),
        ("Relativistic LEO Proper Time (ISS)", "Astrodynamics (Null)", 0.0, 0.0, 1.0, 1e5, 0.0, 0.0,
         "Exact SR+GR = -24.44 us/d (-8.31 ms/340 d); local equivalence principle null",
         "Physically Null (Equivalence Principle)", "Module 2 (New)"),
        ("Terrestrial Doppler / Geomagnetic / Underground", "Evolutionary Baseline (Null)", 2.4, 2.4 / D_40K_mSv_yr, 1e6, 1e7, 1e-11, 2e-4,
         "Baseline Garcia (2026): ENA 0/40 temporal & 0/26 spatial; underground g=+0.243 (radon-controlled)",
         "Below Drift Barrier (2Ne*s << 1)", "Garcia 2026 Baseline"),
        ("Miyake 774/775 CE Episodic Solar Flare", "Evolutionary Episodic (Null)", 150.0, 150.0 / D_40K_mSv_yr, 1.0, 1e4, 2.5e-6, 0.05,
         "1-yr pulse collapses over 2*Ne coalescent window (Delta_pi/pi0 = 1.25e-5 in humans)",
         "Coalescent-Collapsed (2Ne*s < 1)", "Module 4 (New)"),
        ("Acute Commercial / Shuttle Flight (3-17 d)", "Somatic Acute (Reversible Stress)", 150.0, 150.0 / D_40K_mSv_yr, 0.033, 1e5, 3e-4, 0.04,
         "<=0.06 LT-HSC divisions; 2-8 mSv (Brojakowska median 12 d); GC demargination & 96% snRNA reversal",
         "Transient Physiological Stress (No Clonal Sweep)", "Module 3 Phase 0A-0B (New)"),
        ("Chromatin-Tethered Organic RP (r < 4.2 nm)", "Sub-cellular (Viable Bounded)", 0.0, 0.0, 1e-6, 1e5, 1e-4, 20.0,
         "FAD-TrpH / SQ-Asc (tau_coh 1-5 us >= T_L): 5-22% Geo-HMF MFE if directly at chromatin",
         "Bounded Viable Window (Requires Chromatin Tethering)", "Module 1 (New)"),
        ("Intracellular 3'-OH PCPT Polymerase Tunneling", "Sub-cellular (Deterministic Active)", 0.0, 0.0, 1e-3, 1e8, 0.10, 2e7,
         "Eckart kappa_H = 1.62-3.75 (KIE_obs=2.31-3.28); R_DA strain +/-0.05 A -> 1.32x; 10/10 PDB H-bonds n-1..n-5",
         "Deterministic Quantum Catalysis (Active)", "Module 1 & Garcia 2026"),
        ("LEO SAA x Circadian DDR Gating (180-340 d)", "Somatic Modulator (Active)", 146.0, 146.0 / D_40K_mSv_yr, 0.93, 1e5, 0.05, 1e4,
         "6.13 core SAA passes/d (B<=20.6 uT) x circadian DDR -> 5.1% DSB & 15.7% quadratic misrepair B^2",
         "Mechanistic Amplifying Modulator (Active)", "Module 2 (New)"),
        ("Chronic LEO / Mars LT-HSC Selection (>100 mSv)", "Somatic Chronic (Active Sweep)", 274.0, 274.0 / D_40K_mSv_yr, 2.74, 1e5, 0.45, 4.99e4,
         "Mars 1000 d (750 mSv) + 10-15 yr -> VAF 1.58-7.91% (TP53/DNMT3A/PPM1D); 2*N_HSC*s_eff >> 1",
         "Above Somatic Selection Threshold (Active)", "Module 3 (New)"),
        ("Archean High-Flux GCR (3.8 Ga, 50x GCR)", "Evolutionary Deep-Time (Active)", 120.0, 120.0 / D_40K_mSv_yr, 5e8, 1e8, 1e-6, 200.0,
         "Sustained >10^8 yr microbial high-Ne selection on repair/mutagenesis (2*Ne*s ~ 200 >> 1)",
         "Above Evolutionary Drift Barrier (Active)", "Garcia 2026 & Module 4"),
    ]
    cols = ["regime", "domain", "dose_rate_mSv_yr", "ratio_to_40K_floor", "timescale_yr",
            "N_eff", "s_eff_per_gen", "two_N_s_eff", "quantitative_anchor", "phase_verdict", "provenance"]
    df_phase = pd.DataFrame(regimes, columns=cols)
    df_phase.to_csv(OUT_DATA / "m4_unified_phase_diagram.csv", index=False)
    return df_phase


# ==============================================================================
# SECTION 3: PROSPECTIVE WET-LAB POWER & ASSAY REALISM (CFU WGS vs DUPLEX SEQ)
# ==============================================================================
def section_3_prospective_power_calculations():
    """
    Analytically powered wet-lab comparison prioritizing:
      (1) Clonal CD34+ HSPC CFU expansion + 30x WGS (standard error-free per-cell mutation count,
          directly measuring ~15-20 SNVs/yr basal + radiation-induced SNVs, indels, SVs, and
          clustered breaks per single stem cell; ~50 colonies/donor -> exact Poisson/NB power).
      (2) Error-corrected Duplex Sequencing (NanoSeq / CODEC) showing realistic consensus-depth
          requirements: N_bases = M_req / f_mut (explicitly proving why low-depth bulk duplex
          cannot detect 10%-20% shifts without tens of Gb of consensus coverage).
      (3) Mandatory protocol caveats for Fpg/OGG1/UDG/ddNTP enzymatic lesion pre-treatment
          (AP-lyase phosphodiester strand cleavage risk + mandatory post-ddNTP SPRI bead cleanup)
          and microsatellite instability (MMR slippage readout, NOT direct ionizing-radiation clustered DSBs).
    """
    # --- 3A. Clonal CD34+ HSPC CFU + 30x WGS Power ---
    # Human HSC accumulates ~16.8 SNVs/year (Lee-Six et al. 2018; Mitchell et al. 2022) -> ~840 SNVs at age 50.
    # For a 180-d ISS (100 mSv) or 340-d ISS (150 mSv) or Mars-analog 500 mSv ex vivo/in vivo exposure:
    # Radiation-induced clonal mutation yield in human HSPCs: ~40-60 SNVs/Gy (or ~5-10 indels/Gy, 1-2 SVs/Gy).
    # In a longitudinal paired pre- vs post-flight (or ex vivo irradiated vs sham) CD34+ CFU design:
    #   Baseline new mutations over 6-12 months (age-matched control): mu_0 ~ 12 SNVs/cell (or 0.8 indels/cell, 0.05 SVs/cell)
    #   Wait: in ex vivo controlled CD34+ HSPC irradiation (0 vs 100 vs 500 mGy GCRsim / proton + circadian phase gating),
    #   both arms share the same donor baseline (~800 inherited/prior SNVs), so comparing paired donors or single-cell
    #   newly acquired lesions (or radiation-specific ID8/ID6 microhomology deletions & balanced inversions/SVs, where
    #   background is near-zero: ~0.05-0.2 events/colony!):
    #   For radiation-specific ID6/ID8 + structural variants (SVs):
    #     Control rate lambda_0 = 0.15 events/colony; 100 mGy = 0.45 events/colony (3x); 250 mGy = 0.90 events/colony; 500 mGy = 1.65 events/colony
    #     Circadian gating test at 500 mGy (DDR nadir vs DDR peak, 15.7% modulation from Module 2):
    #     lambda_peak = 1.65 vs lambda_nadir = 1.91 events/colony (or total induced SNVs: 25 vs 29 per colony -> delta = 4 SNVs)
    cfu_rows = []
    alpha = 0.01  # strict two-sided alpha = 0.01
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)

    def poisson_two_sample_power(lam1, lam2, n_per_arm, alpha_2s=0.01):
        """Exact normal-approximation (variance-stabilized sqrt) power for two-arm Poisson counts."""
        za = stats.norm.ppf(1.0 - alpha_2s / 2.0)
        # Total expected events per arm: M1 = n*lam1, M2 = n*lam2
        # Variance-stabilizing z = (2*sqrt(M2) - 2*sqrt(M1)) / sqrt(2) = sqrt(2*n)*(sqrt(lam2) - sqrt(lam1))
        ncp = math.sqrt(2.0 * n_per_arm) * abs(math.sqrt(lam2) - math.sqrt(lam1))
        return float(1.0 - stats.norm.cdf(za - ncp) + stats.norm.cdf(-za - ncp))

    cfu_designs = [
        ("Ex vivo 100 mGy vs Sham (ID6/ID8 + SVs)", 0.15, 0.45, "Radiation-specific MMEJ deletions & SVs"),
        ("Ex vivo 250 mGy vs Sham (ID6/ID8 + SVs)", 0.15, 0.90, "Radiation-specific MMEJ deletions & SVs"),
        ("Ex vivo 500 mGy vs Sham (Induced SNVs + Indels)", 1.0, 26.0, "De novo SNVs+indels above sham baseline"),
        ("Circadian DDR Nadir vs Peak at 500 mGy (+15.7% B^2 SVs/ID6)", 1.65, 1.91, "Direct test of Module 2 SAA x circadian gating"),
        ("ISS 180 d (100 mSv) Paired Pre vs Post (ID6/ID8 + SVs)", 0.15, 0.45, "In vivo astronaut CD34+ CFU longitudinal"),
        ("ISS 340 d (150 mSv) Paired Pre vs Post (ID6/ID8 + SVs)", 0.15, 0.60, "In vivo 1-yr mission CD34+ CFU longitudinal"),
    ]
    for label, lam0, lam1, endpoint in cfu_designs:
        # Compute required colonies per arm for 80% and 90% power at alpha=0.01
        n80, n90 = None, None
        for n_col in range(5, 5001):
            pw = poisson_two_sample_power(lam0, lam1, n_col, alpha)
            if n80 is None and pw >= 0.80:
                n80 = n_col
            if n90 is None and pw >= 0.90:
                n90 = n_col
                break
        # Cost estimate for 30x human WGS (~$450/colony at current NovaSeq X pricing)
        cfu_rows.append({
            "design": label,
            "endpoint": endpoint,
            "lambda_control_per_CFU": lam0,
            "lambda_exposed_per_CFU": lam1,
            "fold_change": round(lam1 / lam0, 3),
            "power_at_50_CFUs_arm": round(poisson_two_sample_power(lam0, lam1, 50, alpha), 4),
            "power_at_100_CFUs_arm": round(poisson_two_sample_power(lam0, lam1, 100, alpha), 4),
            "CFUs_per_arm_80pct_alpha01": n80,
            "CFUs_per_arm_90pct_alpha01": n90,
            "est_30x_WGS_Gb_80pct_both_arms": round(2.0 * n80 * 90.0, 1) if n80 else None,
        })
    df_cfu = pd.DataFrame(cfu_rows)
    df_cfu.to_csv(OUT_DATA / "m4_wetlab_cd34_cfu_power.csv", index=False)

    # --- 3B. Bulk Duplex Sequencing (NanoSeq / CODEC) Consensus-Depth Power Bounds ---
    # Somatic mutation frequency f_mut in adult human blood / HSPCs:
    #   Total SNV burden at age 45: ~750 SNVs / 6e9 diploid bp => f_mut ~ 1.25e-7 / bp (or ~2.5e-7 / haploid bp)
    #   Newly induced mutations over a 100-500 mGy exposure: Delta_f ~ 8e-10 to 4e-9 / bp (only 0.6%-3.2% of total!)
    #   To detect a relative shift delta_rel = (f1 - f0) / f0 at alpha=0.01, power=0.80:
    #   Required independent mutation counts per arm M_req = ((z_a + z_b)^2 / (2*(sqrt(1+delta_rel) - 1)^2))
    #   Required duplex consensus bases per arm: N_bases = M_req / f0
    z_b = stats.norm.ppf(0.80)
    duplex_rows = []
    f0_hspc = 2.0e-7  # basal somatic SNV frequency per duplex bp (age ~40-50 human blood)
    f0_indel = 1.5e-8  # basal somatic indel frequency per duplex bp
    f0_de_novo_cord = 1.5e-8  # neonatal cord-blood CD34+ HSPC low-background baseline!

    for regime_name, f0, delta_rel in [
        ("Adult PBMC bulk SNVs: 100 mGy (+0.8% over basal)", f0_hspc, 0.008),
        ("Adult PBMC bulk SNVs: 500 mGy (+4.0% over basal)", f0_hspc, 0.040),
        ("Adult PBMC bulk SNVs: 10% shift (e.g., severe stress)", f0_hspc, 0.100),
        ("Adult PBMC bulk SNVs: 20% shift (optimistic)", f0_hspc, 0.200),
        ("Adult PBMC bulk Indels/MMEJ: 500 mGy (+35% over basal)", f0_indel, 0.350),
        ("Cord-blood CD34+ low-basal SNVs: 500 mGy (+55% over basal)", f0_de_novo_cord, 0.550),
        ("Cord-blood CD34+ low-basal SNVs: 100 mGy (+11% over basal)", f0_de_novo_cord, 0.110),
    ]:
        # Exact variance-stabilized M_req per arm
        m_req = ((z_a + z_b) ** 2) / (2.0 * (math.sqrt(1.0 + delta_rel) - 1.0) ** 2)
        n_bp_arm = m_req / f0
        n_gb_arm = n_bp_arm / 1e9
        # At ~15x raw reads per duplex consensus base (typical NanoSeq/CODEC efficiency):
        raw_tb_both_arms = (2.0 * n_gb_arm * 15.0) / 1000.0
        duplex_rows.append({
            "assay_scenario": regime_name,
            "basal_f_mut_per_bp": f0,
            "relative_shift_pct": round(100.0 * delta_rel, 2),
            "M_req_events_per_arm": round(m_req, 1),
            "consensus_Gb_per_arm_80pct": round(n_gb_arm, 2),
            "raw_seq_Tb_both_arms_15x": round(raw_tb_both_arms, 3),
            "feasibility": "Impractical (>50 Tb raw)" if raw_tb_both_arms > 50 else ("Challenging (5-50 Tb)" if raw_tb_both_arms > 5 else "Feasible (<5 Tb)"),
        })
    df_dup = pd.DataFrame(duplex_rows)
    df_dup.to_csv(OUT_DATA / "m4_wetlab_duplex_power.csv", index=False)

    # Power curve grid for Figure 6 (consensus Gb per arm vs power for delta_rel in {2%, 5%, 10%, 20%, 55%})
    gb_grid = np.logspace(-0.5, 4.0, 60)  # 0.316 Gb to 10,000 Gb consensus per arm
    pcurve_rows = []
    for label, f0, dr in [
        ("Adult bulk SNV (+4%, 500 mGy)", f0_hspc, 0.04),
        ("Adult bulk SNV (+10%)", f0_hspc, 0.10),
        ("Adult bulk SNV (+20%)", f0_hspc, 0.20),
        ("Adult bulk Indel (+35%, 500 mGy)", f0_indel, 0.35),
        ("Cord CD34+ SNV (+55%, 500 mGy)", f0_de_novo_cord, 0.55),
    ]:
        for gb in gb_grid:
            m0 = gb * 1e9 * f0
            m1 = m0 * (1.0 + dr)
            ncp = math.sqrt(2.0) * abs(math.sqrt(m1) - math.sqrt(m0))
            pw = float(1.0 - stats.norm.cdf(z_a - ncp) + stats.norm.cdf(-z_a - ncp))
            pcurve_rows.append({
                "scenario": label,
                "consensus_Gb_per_arm": round(float(gb), 4),
                "power_alpha01": round(pw, 5),
            })
    pd.DataFrame(pcurve_rows).to_csv(OUT_DATA / "m4_wetlab_duplex_power_curves.csv", index=False)
    return df_cfu, df_dup


if __name__ == "__main__":
    print("=== MODULE 4: MIYAKE COALESCENT COLLAPSE, UNIFIED PHASE DIAGRAM & WET-LAB POWER ===")
    df_miy = section_1_miyake_coalescent_collapse()
    print("\n--- Section 1: Episodic Miyake 774/775 CE Coalescent Collapse ---")
    print(df_miy[["lineage", "Ne", "pulse_generations", "delta_pi_over_pi0",
                  "P_surv_neutral_100gen", "P_surv_pulsed_100gen", "coalescent_verdict"]].to_string(index=False))

    df_phase = section_2_unified_phase_diagram()
    print("\n--- Section 2: Unified Multi-Scale Drift-Barrier Phase Diagram ---")
    print(df_phase[["regime", "domain", "ratio_to_40K_floor", "two_N_s_eff", "phase_verdict"]].to_string(index=False))

    df_cfu, df_dup = section_3_prospective_power_calculations()
    print("\n--- Section 3A: Prioritized Clonal CD34+ HSPC CFU + 30x WGS Power (alpha=0.01) ---")
    print(df_cfu[["design", "fold_change", "power_at_50_CFUs_arm", "CFUs_per_arm_80pct_alpha01",
                  "est_30x_WGS_Gb_80pct_both_arms"]].to_string(index=False))

    print("\n--- Section 3B: Bulk Duplex Sequencing (NanoSeq/CODEC) Consensus-Depth Power Bounds ---")
    print(df_dup[["assay_scenario", "relative_shift_pct", "M_req_events_per_arm",
                  "consensus_Gb_per_arm_80pct", "raw_seq_Tb_both_arms_15x", "feasibility"]].to_string(index=False))
