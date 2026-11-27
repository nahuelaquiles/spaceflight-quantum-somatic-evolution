#!/usr/bin/env python3
"""
Module 4: Episodic Miyake 774/775 CE Coalescent Dilution + Rare-Lineage Branching Check,
Arithmetically Exact Multi-Scale Phase Diagram (separating sub-cellular physical constraints
from population/somatic drift-barrier and kinetic time-limitation regimes), and Prospective
Wet-Lab Power Calculations (Exact Conditional Two-Sample Poisson Test + Inter-Donor
Negative-Binomial Overdispersion Sensitivity for Clonal CD34+ HSPC CFU 30x WGS vs.
Bulk Duplex Sequencing NanoSeq / CODEC).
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

SEC_PER_YR = 365.25 * 86400.0


# ==============================================================================
# SECTION 1: EPISODIC MIYAKE 774/775 CE COALESCENT DILUTION & BRANCHING CHECK
# ==============================================================================
def section_1_miyake_coalescent_collapse():
    """
    Model a 1-year cosmic-ray radiation spike (Miyake 774/775 CE, ~100x transient
    annual GCR/SPE enhancement -> eps_mu = 0.25 over 1 year) across five taxa:
      - Exact analytical coalescent dilution bound: Delta_pi/pi0 = eps_mu * (1 - exp(-g_pulse / (2*Ne))).
      - 10,000-replicate Poisson Galton-Watson rare-lineage branching survival check
        comparing a neutral lineage (s=0) vs a 1-generation pulsed lineage (s_pulse=0.05 in gen 1, s=0 thereafter).
    """
    scenarios = [
        ("Bacteria (E. coli, Ne=1e8, 300 gen/yr)", 1e8, 300.0, 0.25),
        ("Yeast (S. cerevisiae, Ne=1e7, 200 gen/yr)", 1e7, 200.0, 0.25),
        ("Drosophila (Ne=1e6, 15 gen/yr)", 1e6, 15.0, 0.25),
        ("Human germline (Ne=1e4, 0.04 gen/yr)", 1e4, 0.04, 0.25),
        ("Conifer/Tree ring cohort (Ne=1e5, 0.02 gen/yr)", 1e5, 0.02, 0.25),
    ]
    n_sim = 10_000
    rows = []
    for label, Ne, gen_per_yr, eps_mu in scenarios:
        g_pulse = max(1.0, gen_per_yr)
        delta_pi_frac = eps_mu * (1.0 - math.exp(-g_pulse / (2.0 * Ne)))

        # 10,000-replicate Poisson Galton-Watson rare-lineage survival check
        k_neutral = RNG.poisson(np.ones(n_sim, dtype=np.float64))
        k_pulsed = RNG.poisson(np.full(n_sim, 1.05, dtype=np.float64))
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
# SECTION 2: ARITHMETICALLY EXACT MULTI-SCALE PHASE DIAGRAM (NO MANUAL OVERRIDES)
# ==============================================================================
def section_2_unified_phase_diagram():
    """
    Place all 12 physical/biological regimes into one strictly self-consistent phase table,
    separating:
      (A) Sub-cellular & astrodynamic physical constraints evaluated on native dimensionless
          physical ratios (Boltzmann/Zeeman, tau_coh/T_L, Delta[H2O2]/(0.01*basal), Eckart kappa_H,
          relativistic |Delta tau/tau|) — without inventing artificial population 2*N*s numbers.
      (B) Somatic & evolutionary population-genetic regimes evaluated strictly programmatically via:
            two_N_s_eff := 2.0 * N_eff * s_eff_per_gen
            realized_generations := timescale_yr / tau_gen_yr
            realized_ln_gain := s_eff_per_gen * realized_generations
          so acute LEO flights (T=12 d, tau_div=280 d, s_flight=0.30 -> 2Ns=60,000 but
          realized_ln_gain = 0.0129) are classified accurately as KINETICALLY TIME-LIMITED,
          not drift-limited!
    """
    D_40K_mSv_yr = 0.17

    # Read freshly computed Module 1 & Module 2 outputs dynamically so zero stale literals exist
    m1_buf = pd.read_csv(OUT_DATA / "m1_antioxidant_buffering_summary.csv")
    phys_1rp = m1_buf[(m1_buf["antioxidant_scenario"].str.contains("Physiological")) &
                      (m1_buf["flux_case"].str.contains("Single RP"))].iloc[0]
    r_crit_nm = float(phys_1rp["r_crit_1pct_basal_nm"])
    pct_basal_1um = float(phys_1rp["pct_basal_at_1um"])

    m2_circ = pd.read_csv(OUT_DATA / "m2_circadian_ddr_gating_summary.csv")
    c24_core = m2_circ[(np.isclose(m2_circ["tau_circ_h"], 24.0)) &
                       (m2_circ["saa_regime"].str.contains("core", case=False)) &
                       (np.isclose(m2_circ["A_circ"], 0.50))].iloc[0]
    b2_mod_24h = float(c24_core["Misrepair_B2_peak_to_trough_pct"])
    dsb_mod_24h = float(c24_core["DSB_peak_to_trough_pct"])

    m2_sum = json.loads((OUT_DATA / "m2_summary.json").read_text())
    net_rel_us_d = float(m2_sum["iss_ephemeris"]["Net_proper_time_us_per_day"])
    rel_frac_mag = abs(net_rel_us_d * 1e-6 / 86400.0)

    # Part A: Sub-cellular & relativistic physical constraints (native dimensionless governing ratios)
    subcell_rows = [
        {
            "regime": "Closed-shell B-DNA Zeeman (50 uT)",
            "domain": "Sub-cellular (Physical Null)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 1e-13,
            "timescale_yr": 1e-13 / SEC_PER_YR,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": 4.017e-57,
            "native_ratio_label": "3-fold triplet P_T = 4.02e-57 (E_Z/kBT = 2.17e-7)",
            "active_channel": False,
            "phase_verdict": "Physically Forbidden (Thermal / GKSL Null)",
            "quantitative_anchor": "Delta_ST = 3.50 eV (131 kBT); 4x4 Davies-GKSL Gibbs invariant",
            "provenance": "Module 1",
        },
        {
            "regime": "Fe-S / G•+ / Free O2•- Radical Pair",
            "domain": "Sub-cellular (Physical Null)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 5e-12,
            "timescale_yr": 5e-12 / SEC_PER_YR,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": 5e-12 / 713.65e-9,
            "native_ratio_label": "tau_coh / T_L(50 uT) = 7.0e-6",
            "active_channel": False,
            "phase_verdict": "Physically Forbidden (Relaxation Null)",
            "quantitative_anchor": "T1,T2 ~ 5 ps - 1 ns << T_L (713.6 ns); Rel MFE <= 6e-9%",
            "provenance": "Module 1",
        },
        {
            "regime": "Cytosolic Organic RP -> Nuclear ROS (1 um)",
            "domain": "Sub-cellular (Buffered Null)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 1e-3,
            "timescale_yr": 1e-3 / SEC_PER_YR,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": pct_basal_1um / 1.0,  # ratio to 1% basal detection floor
            "native_ratio_label": f"Delta[H2O2](1 um) / (1% basal) = {pct_basal_1um:.4f}",
            "active_channel": False,
            "phase_verdict": "Kinetically Extinguished (Unless Chromatin-Bound)",
            "quantitative_anchor": f"5 mM GSH + 30 uM Prx reduces H2O2 to {pct_basal_1um:.4f}% basal at 1 um (r_crit={r_crit_nm:.2f} nm)",
            "provenance": "Module 1 Phase 0D",
        },
        {
            "regime": "Relativistic LEO Proper Time (ISS)",
            "domain": "Astrodynamics (Physical Null)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 340.0 * 86400.0,
            "timescale_yr": 340.0 / 365.25,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": rel_frac_mag,
            "native_ratio_label": f"|Delta tau / tau| = {rel_frac_mag:.2e} (local equivalence null)",
            "active_channel": False,
            "phase_verdict": "Physically Null (Equivalence Principle)",
            "quantitative_anchor": f"Exact SR+GR = {net_rel_us_d:.2f} us/d ({net_rel_us_d*340/1000:.2f} ms/340 d); zero local rate change",
            "provenance": "Module 2",
        },
        {
            "regime": f"Chromatin-Tethered Organic RP (r < {r_crit_nm:.2f} nm)",
            "domain": "Sub-cellular (Bounded Active)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 2e-6,
            "timescale_yr": 2e-6 / SEC_PER_YR,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": 2e-6 / 713.65e-9,
            "native_ratio_label": "tau_coh / T_L(50 uT) = 2.80 (5-22% Geo-HMF MFE if tethered)",
            "active_channel": True,
            "phase_verdict": "Bounded Viable Window (Requires Chromatin Tethering)",
            "quantitative_anchor": f"FAD-TrpH / SQ-Asc (tau_coh 0.5-5 us): 5.1-22.4% Geo-HMF MFE; local H2O2 > 1% basal only for r < {r_crit_nm:.2f} nm",
            "provenance": "Module 1",
        },
        {
            "regime": "Intracellular 3'-OH PCPT Polymerase Tunneling",
            "domain": "Sub-cellular (Deterministic Active)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 0.0,
            "ratio_to_40K_floor": 0.0,
            "timescale_s": 1e-3,
            "timescale_yr": 1e-3 / SEC_PER_YR,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": 3.747,
            "native_ratio_label": "Eckart kappa_H = 1.62-3.75 (dNTP-driven positive control)",
            "active_channel": True,
            "phase_verdict": "Deterministic Quantum Catalysis (Active)",
            "quantitative_anchor": "Eckart kappa_H = 1.62-3.75 (KIE_obs=2.31-3.28); Delta R_DA = 0.05 A -> 1.32x; 10 proximal PDB contacts",
            "provenance": "Module 1 & Garcia 2026",
        },
        {
            "regime": "LEO SAA x Circadian DDR Gating (180-340 d)",
            "domain": "Astrodynamics-Cellular Modulator (Active)",
            "regime_class": "Subcellular_Physical",
            "dose_rate_mSv_yr": 146.0,
            "ratio_to_40K_floor": round(146.0 / D_40K_mSv_yr, 2),
            "timescale_s": 340.0 * 86400.0,
            "timescale_yr": 340.0 / 365.25,
            "tau_gen_yr": np.nan,
            "N_eff": np.nan,
            "s_eff_per_gen": np.nan,
            "two_N_s_eff": np.nan,
            "realized_generations": np.nan,
            "realized_ln_gain": np.nan,
            "native_coupling_ratio": round(b2_mod_24h / 5.0, 3),  # ratio to 5% a priori F2 modulation threshold
            "native_ratio_label": f"B^2 gating ({b2_mod_24h:.2f}%) / 5% F2 criterion = {b2_mod_24h/5.0:.2f}",
            "active_channel": True,
            "phase_verdict": "Mechanistic Amplifying Modulator (Active)",
            "quantitative_anchor": f"6.13 core SAA passes/d x 24.0 h circadian DDR -> {dsb_mod_24h:.2f}% DSB & {b2_mod_24h:.2f}% quadratic misrepair B^2",
            "provenance": "Module 2",
        },
    ]

    # Part B: Population & Somatic Selection-Drift Regimes — 100% programmatic arithmetic!
    # Every row satisfies EXACTLY: two_N_s_eff == 2.0 * N_eff * s_eff_per_gen
    # and realized_ln_gain == s_eff_per_gen * (timescale_yr / tau_gen_yr)
    pop_specs = [
        ("Terrestrial Doppler / Geomagnetic / Underground", "Evolutionary Baseline (Drift Null)",
         2.4, 1e6, 1.0 / 300.0, 1e7, 1e-11, False,
         "Below Drift Barrier (2*Ne*s << 1)",
         "Garcia (2026) PLOS ONE: weak-field channels remain orders of magnitude below Kimura-Ohta barrier",
         "Garcia 2026 Baseline"),
        ("Miyake 774/775 CE Episodic Solar Flare (Human)", "Evolutionary Episodic (Coalescent Null)",
         150.0, 1.0, 25.0, 1e4, 2.5e-6, False,
         "Coalescent-Collapsed (2*Ne*s_bar << 1)",
         "1-yr 100x pulse diluted over 2*Ne=20,000 generations (Delta_pi/pi0 = 1.25e-5; time-avg 2Ns=0.05)",
         "Module 4"),
        ("Acute Commercial / Shuttle Flight (12 d)", "Somatic Acute (Time-Limited Stress)",
         150.0, 12.0 / 365.25, 280.0 / 365.25, 1e5, 0.30, False,
         "Kinetically Time-Limited (2Ns >> 1 but Delta ln K = 0.013 << 1)",
         "0.043 LT-HSC divisions in 12 d -> 1.29% clonal growth (0/10,000 sweeps); transient GC stress dominates",
         "Module 3 Phase 0A-0B"),
        ("ISS 340 d Conditional Scenario (150 mSv label)", "Somatic Chronic LEO (Conditional Moderate)",
         161.0, 340.0 / 365.25, 280.0 / 365.25, 1e5, 0.50, True,
         "Above Drift Barrier & Moderate Kinetic Gain (Delta ln K = 0.61)",
         "1.21 LT-HSC divisions during 340 d (assigned s=0.50) -> 1.83x in-flight expansion; requires longitudinal verification",
         "Module 3"),
        ("Mars 1000 d Conditional Scenario (750 mSv label)", "Somatic Deep-Space (Conditional Sweep)",
         274.0, 1000.0 / 365.25, 280.0 / 365.25, 1e5, 0.65, True,
         "Above Drift Barrier & Strong Kinetic Sweep (Delta ln K = 2.32)",
         "3.57 LT-HSC divisions during 1000 d (assigned s=0.65) -> 10.2x in-flight expansion -> post-mission CHIP",
         "Module 3"),
        ("Archean High-Flux GCR (3.8 Ga, 50x GCR)", "Evolutionary Deep-Time (Active)",
         120.0, 5e8, 1.0 / 300.0, 1e8, 1e-6, True,
         "Above Evolutionary Drift Barrier (2*Ne*s = 200 >> 1)",
         "Sustained >10^8 yr microbial high-Ne selection on repair/mutagenesis under early-Earth GCR flux",
         "Garcia 2026 & Module 4"),
    ]
    pop_rows = []
    for (name, dom, dose_yr, T_yr, tau_g_yr, N_eff, s_gen, active, verdict, anchor, prov) in pop_specs:
        two_N_s = 2.0 * N_eff * s_gen
        n_gen = T_yr / tau_g_yr
        ln_gain = s_gen * n_gen
        pop_rows.append({
            "regime": name,
            "domain": dom,
            "regime_class": "Population_Selection",
            "dose_rate_mSv_yr": dose_yr,
            "ratio_to_40K_floor": round(dose_yr / D_40K_mSv_yr, 2),
            "timescale_s": T_yr * SEC_PER_YR,
            "timescale_yr": T_yr,
            "tau_gen_yr": tau_g_yr,
            "N_eff": N_eff,
            "s_eff_per_gen": s_gen,
            "two_N_s_eff": two_N_s,
            "realized_generations": n_gen,
            "realized_ln_gain": ln_gain,
            "native_coupling_ratio": min(two_N_s, ln_gain) if two_N_s >= 1.0 else two_N_s,
            "native_ratio_label": f"2Ns={two_N_s:.3g}, Delta_lnK={ln_gain:.3g}",
            "active_channel": active,
            "phase_verdict": verdict,
            "quantitative_anchor": anchor,
            "provenance": prov,
        })

    df_phase = pd.DataFrame(subcell_rows + pop_rows)
    df_phase.to_csv(OUT_DATA / "m4_unified_phase_diagram.csv", index=False)
    return df_phase


# ==============================================================================
# SECTION 3: EXACT CONDITIONAL POISSON + OVERDISPERSION WET-LAB POWER
# ==============================================================================
def exact_conditional_poisson_power(lam0, lam1, n_per_arm, alpha_2s=0.01):
    """
    Exact statistical power of the two-sided conditional exact test (C-test / Przyborowski & Wilenski 1940)
    comparing two Poisson counts X0 ~ Poisson(n*lam0) and X1 ~ Poisson(n*lam1).
    Conditional on S = X0 + X1, X1 | S ~ Binomial(S, p_alt) with p_alt = lam1 / (lam0 + lam1),
    tested against H0: p = 0.5 using exact two-sided binomial p-value <= alpha_2s.
    """
    mu0 = n_per_arm * lam0
    mu1 = n_per_arm * lam1
    mu_tot = mu0 + mu1
    p_alt = mu1 / mu_tot

    # Sum over support of S covering > 1 - 1e-12 probability mass
    s_lo = max(1, int(stats.poisson.ppf(1e-12, mu_tot)))
    s_hi = int(stats.poisson.ppf(1.0 - 1e-12, mu_tot)) + 1
    s_vals = np.arange(s_lo, s_hi + 1)
    pmf_s = stats.poisson.pmf(s_vals, mu_tot)

    # For each total count S, find exact two-sided rejection region under H0 (p=0.5):
    # By symmetry of Binomial(S, 0.5), two-sided p-value <= alpha iff X1 <= k_lo or X1 >= S - k_lo,
    # where k_lo is largest k < S/2 such that 2 * BinomCDF(k; S, 0.5) <= alpha.
    k_lo_arr = stats.binom.ppf(alpha_2s / 2.0, s_vals, 0.5).astype(int)
    # Adjust k_lo strictly so 2 * binom.cdf(k_lo, s, 0.5) <= alpha_2s + 1e-15
    # (binom.ppf returns smallest k with cdf >= q, so decrement by 1 whenever cdf > alpha/2)
    cdf_at_k = stats.binom.cdf(k_lo_arr, s_vals, 0.5)
    k_lo_arr = np.where(cdf_at_k > (alpha_2s / 2.0) + 1e-15, k_lo_arr - 1, k_lo_arr)
    # Exclude degenerate case where rejection regions overlap (only if alpha >= 1, impossible here)
    has_rej = k_lo_arr >= 0
    k_hi_arr = s_vals - k_lo_arr

    # Conditional rejection probability P(X1 <= k_lo or X1 >= k_hi | S, p_alt)
    p_rej_given_s = np.zeros_like(pmf_s)
    if np.any(has_rej):
        s_r = s_vals[has_rej]
        kl = k_lo_arr[has_rej]
        kh = k_hi_arr[has_rej]
        # P(X <= kl) + P(X >= kh) = cdf(kl) + sf(kh - 1)
        p_rej_given_s[has_rej] = stats.binom.cdf(kl, s_r, p_alt) + stats.binom.sf(kh - 1, s_r, p_alt)

    return float(np.sum(pmf_s * p_rej_given_s))


def nb_overdispersed_n80(lam0, lam1, phi_donor=0.25, alpha_2s=0.01, target_power=0.80):
    """
    Analytical negative-binomial dispersion-adjusted sample size per arm (variance = mu + phi*mu^2)
    quantifying sensitivity to inter-donor / clonal overdispersion phi_donor (e.g. phi = 0.25).
    Uses exact score/Wald variance ratio inflation factor over the exact conditional Poisson n80:
        Var_NB(X) / Var_Pois(X) = 1 + phi * lam
    for each arm on the log-rate-ratio scale:
        Var(log(Xbar1/Xbar0)) = (1/n) * [ (1/lam0 + phi) + (1/lam1 + phi) ]
    """
    z_a = stats.norm.ppf(1.0 - alpha_2s / 2.0)
    z_b = stats.norm.ppf(target_power)
    delta_log = abs(math.log(lam1 / lam0))
    var_unit_nb = (1.0 / lam0 + phi_donor) + (1.0 / lam1 + phi_donor)
    var_unit_pois = (1.0 / lam0) + (1.0 / lam1)
    n_nb_wald = math.ceil(((z_a + z_b) ** 2) * var_unit_nb / (delta_log ** 2))
    inflation = var_unit_nb / var_unit_pois
    return int(n_nb_wald), round(inflation, 3)


def section_3_prospective_power_calculations():
    """
    Compute exact two-sided conditional Poisson power (from n=1) + inter-donor negative-binomial
    overdispersion sensitivity (phi=0.25) for Clonal CD34+ HSPC CFU + 30x WGS, alongside
    consensus-depth power bounds for bulk duplex sequencing (NanoSeq / CODEC).
    Dynamically reads primary 24.0 h circadian B^2 modulation from Module 2.
    """
    m2_circ = pd.read_csv(OUT_DATA / "m2_circadian_ddr_gating_summary.csv")
    c24 = m2_circ[(np.isclose(m2_circ["tau_circ_h"], 24.0)) &
                  (m2_circ["saa_regime"].str.contains("core", case=False)) &
                  (np.isclose(m2_circ["A_circ"], 0.50))].iloc[0]
    b2_mod_24h = float(c24["Misrepair_B2_peak_to_trough_pct"]) / 100.0
    lam_circ_nadir = round(1.65 * (1.0 + b2_mod_24h), 4)

    alpha = 0.01
    cfu_designs = [
        ("Ex vivo 100 mGy vs Sham (ID8/ID6 + SVs)", 0.15, 0.45,
         "Radiation-associated deletions (ID8 NHEJ / ID6 MMEJ) & SVs"),
        ("Ex vivo 250 mGy vs Sham (ID8/ID6 + SVs)", 0.15, 0.90,
         "Radiation-associated deletions (ID8 NHEJ / ID6 MMEJ) & SVs"),
        ("Ex vivo 500 mGy vs Sham (De novo SNVs + Indels)", 1.0, 26.0,
         "Newly acquired SNVs + indels above sham baseline"),
        (f"Circadian DDR Nadir vs Peak at 500 mGy (+{100*b2_mod_24h:.2f}% B^2, 24.0 h)", 1.65, lam_circ_nadir,
         "Direct test of Module 2 primary 24.0 h SAA x circadian gating"),
        ("ISS 180 d (~100 mSv / ~72 mGy) Paired Pre vs Post (ID8/ID6 + SVs)", 0.15, 0.45,
         "In vivo longitudinal CD34+ CFU (illustrative rate calibrated to 100 mGy)"),
        ("ISS 340 d (~150 mSv / ~136 mGy) Paired Pre vs Post (ID8/ID6 + SVs)", 0.15, 0.60,
         "In vivo 1-yr mission longitudinal CD34+ CFU"),
    ]

    cfu_rows = []
    for label, lam0, lam1, endpoint in cfu_designs:
        # Exact conditional Poisson search starting from n = 1
        n80, n90 = None, None
        for n_col in range(1, 5001):
            pw = exact_conditional_poisson_power(lam0, lam1, n_col, alpha)
            if n80 is None and pw >= 0.80:
                n80 = n_col
            if n90 is None and pw >= 0.90:
                n90 = n_col
                break
        # Normal variance-stabilized approximation for transparent comparison
        za = stats.norm.ppf(1.0 - alpha / 2.0)
        zb = stats.norm.ppf(0.80)
        n80_norm_approx = int(math.ceil(((za + zb) ** 2) / (2.0 * (math.sqrt(lam1) - math.sqrt(lam0)) ** 2)))
        # Inter-donor negative-binomial overdispersion sensitivity (phi_donor = 0.25)
        n80_nb_phi025, nb_infl = nb_overdispersed_n80(lam0, lam1, phi_donor=0.25, alpha_2s=alpha)

        cfu_rows.append({
            "design": label,
            "endpoint": endpoint,
            "lambda_control_per_CFU": lam0,
            "lambda_exposed_per_CFU": lam1,
            "fold_change": round(lam1 / lam0, 4),
            "power_at_50_CFUs_arm_exact": round(exact_conditional_poisson_power(lam0, lam1, 50, alpha), 4),
            "power_at_100_CFUs_arm_exact": round(exact_conditional_poisson_power(lam0, lam1, 100, alpha), 4),
            "CFUs_per_arm_80pct_exact_alpha01": n80,
            "CFUs_per_arm_90pct_exact_alpha01": n90,
            "CFUs_per_arm_80pct_norm_approx": n80_norm_approx,
            "CFUs_per_arm_80pct_NB_phi025": n80_nb_phi025,
            "NB_phi025_variance_inflation": nb_infl,
            "est_30x_WGS_Gb_80pct_both_arms": round(2.0 * n80 * 90.0, 1) if n80 else None,
        })
    df_cfu = pd.DataFrame(cfu_rows)
    df_cfu.to_csv(OUT_DATA / "m4_wetlab_cd34_cfu_power.csv", index=False)

    # Exact conditional Poisson CFU power curves for Figure 6a (saved directly to CSV so Fig 6a uses exact curves!)
    n_curve_pts = sorted(set([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 22, 25, 30, 35, 40, 44, 50, 60, 70, 80,
                              90, 100, 125, 150, 200, 250, 300, 350, 400, 450, 500, 600, 750, 1000]))
    cfu_curve_rows = []
    for idx_r in [2, 1, 5, 0, 3]:  # 500 mGy SNV, 250 mGy, ISS 340 d, 100 mGy, Circadian 24.0 h
        row = df_cfu.iloc[idx_r]
        for n_c in n_curve_pts:
            pw_ex = exact_conditional_poisson_power(row["lambda_control_per_CFU"], row["lambda_exposed_per_CFU"], n_c, alpha)
            cfu_curve_rows.append({
                "design": row["design"],
                "n_cfus_per_arm": n_c,
                "power_exact_alpha01": round(pw_ex, 5),
            })
    pd.DataFrame(cfu_curve_rows).to_csv(OUT_DATA / "m4_wetlab_cd34_cfu_power_curves.csv", index=False)

    # --- 3B. Bulk Duplex Sequencing (NanoSeq / CODEC) Consensus-Depth Power Bounds ---
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(0.80)
    duplex_rows = []
    f0_hspc = 2.0e-7
    f0_indel = 1.5e-8
    f0_de_novo_cord = 1.5e-8

    for regime_name, f0, delta_rel in [
        ("Adult PBMC bulk SNVs: 100 mGy (+0.8% over basal)", f0_hspc, 0.008),
        ("Adult PBMC bulk SNVs: 500 mGy (+4.0% over basal)", f0_hspc, 0.040),
        ("Adult PBMC bulk SNVs: 10% shift (e.g., severe stress)", f0_hspc, 0.100),
        ("Adult PBMC bulk SNVs: 20% shift (optimistic)", f0_hspc, 0.200),
        ("Adult PBMC bulk Indels/ID8: 500 mGy (+35% over basal)", f0_indel, 0.350),
        ("Cord-blood CD34+ low-basal SNVs: 500 mGy (+55% over basal)", f0_de_novo_cord, 0.550),
        ("Cord-blood CD34+ low-basal SNVs: 100 mGy (+11% over basal)", f0_de_novo_cord, 0.110),
    ]:
        # Large-count regime (M_req >= 67): asymptotic variance-stabilized Poisson formula matches exact C-test to <0.5%
        m_req = ((z_a + z_b) ** 2) / (2.0 * (math.sqrt(1.0 + delta_rel) - 1.0) ** 2)
        n_bp_arm = m_req / f0
        n_gb_arm = n_bp_arm / 1e9
        raw_tb_both_arms = (2.0 * n_gb_arm * 15.0) / 1000.0
        duplex_rows.append({
            "assay_scenario": regime_name,
            "basal_f_mut_per_bp": f0,
            "relative_shift_pct": round(100.0 * delta_rel, 2),
            "M_req_events_per_arm": round(m_req, 1),
            "consensus_Gb_per_arm_80pct": round(n_gb_arm, 2),
            "raw_seq_Tb_both_arms_15x": round(raw_tb_both_arms, 3),
            "feasibility": "Impractical (>50 Tb raw both arms)" if raw_tb_both_arms > 50 else ("Challenging (5-50 Tb both arms)" if raw_tb_both_arms > 5 else "Feasible (<5 Tb both arms)"),
        })
    df_dup = pd.DataFrame(duplex_rows)
    df_dup.to_csv(OUT_DATA / "m4_wetlab_duplex_power.csv", index=False)

    gb_grid = np.logspace(-0.5, 4.0, 60)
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
    print("=== MODULE 4: MIYAKE COALESCENT DILUTION, EXACT PHASE DIAGRAM & EXACT WET-LAB POWER ===")
    df_miy = section_1_miyake_coalescent_collapse()
    print("\n--- Section 1: Episodic Miyake 774/775 CE Coalescent Dilution & Branching Check ---")
    print(df_miy[["lineage", "Ne", "pulse_generations", "delta_pi_over_pi0",
                  "P_surv_neutral_100gen", "P_surv_pulsed_100gen", "coalescent_verdict"]].to_string(index=False))

    df_phase = section_2_unified_phase_diagram()
    print("\n--- Section 2: Arithmetically Exact Multi-Scale Phase Diagram ---")
    print(df_phase[["regime", "regime_class", "two_N_s_eff", "realized_ln_gain", "native_coupling_ratio", "phase_verdict"]].to_string(index=False))

    df_cfu, df_dup = section_3_prospective_power_calculations()
    print("\n--- Section 3A: Exact Conditional Poisson + NB Overdispersion CD34+ CFU Power (alpha=0.01) ---")
    print(df_cfu[["design", "fold_change", "power_at_50_CFUs_arm_exact", "CFUs_per_arm_80pct_exact_alpha01",
                  "CFUs_per_arm_80pct_norm_approx", "CFUs_per_arm_80pct_NB_phi025", "est_30x_WGS_Gb_80pct_both_arms"]].to_string(index=False))

    print("\n--- Section 3B: Bulk Duplex Sequencing (NanoSeq/CODEC) Consensus-Depth Power Bounds ---")
    print(df_dup[["assay_scenario", "relative_shift_pct", "M_req_events_per_arm",
                  "consensus_Gb_per_arm_80pct", "raw_seq_Tb_both_arms_15x", "feasibility"]].to_string(index=False))
