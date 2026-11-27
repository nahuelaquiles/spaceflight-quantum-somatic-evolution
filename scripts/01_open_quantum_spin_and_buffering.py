#!/usr/bin/env python3
"""
Module 1: Open-Quantum Sub-Cellular Boundary, Stochastic Liouville Equation (SLE),
3D Reaction-Diffusion Antioxidant Quenching, and RCSB PDB 3'-OH PCPT Structural Anchor.

Enforces rigorous open-quantum and structural constraints:
  - Constructs explicit 4x4 Liouville-space Davies-GKSL master-equation superoperators to verify
    exact Gibbs detailed-balance stationarity across bath couplings for both closed-shell B-DNA
    (Delta_ST = 3.50 eV) and Watson-Crick tautomeric transfer (Delta_G = 0.386 eV).
  - Excludes direct radiolytic guanine radical cations (G•+) from coherent radical-pair claims.
  - Explicitly models physiological millimolar GSH, SOD, catalase, and peroxiredoxin buffering
    via 3D spherical reaction-diffusion with exact continuous root r_crit (bisection) and
    exact continuous linear-superposition source count at 1 um.
  - Computes 1D asymmetric Eckart 3'-OH PCPT tunneling via adaptive Gauss-Kronrod quadrature
    (scipy.integrate.quad), cross-checked against 64-point Gauss-Legendre quadrature.
  - Unpacks all altLoc conformers in RCSB mmCIF polymerase structures (6TNY, 3NCI, 3IAY, 1LV5, 2HQA)
    and transparently reports ternary contact status, cryo-EM resolution bounds (6TNY), and apo control (2HQA).
"""
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, linalg
from Bio.PDB import MMCIFParser

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = REPO_ROOT / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
PDB_DIR = Path(os.environ.get("SPACEFLIGHT_PDB_DIR", str(REPO_ROOT / "raw_data" / "pdb_structures")))

# Physical constants (CODATA 2018)
KB_EV = 8.617333262e-5       # eV / K
T_PHYS = 310.15              # K (37 C)
KBT_EV = KB_EV * T_PHYS      # 0.02672666 eV
HBAR_EV_S = 6.582119569e-16  # eV s
H_EV_S = 4.135667696e-15     # eV s
C_CM_S = 2.99792458e10       # cm / s
MU_B_EV_T = 5.7883818060e-5  # eV / T
G_E = 2.00231930436256
GAMMA_E = G_E * MU_B_EV_T / HBAR_EV_S  # rad s^-1 T^-1 (~1.76086e11)
N_AVOGADRO = 6.02214076e23


def solve_davies_gksl_2level(delta_e_ev, eta_vals=(0.05, 0.25, 1.0, 5.0), dephasing_scale=0.5, degeneracy_upper=1):
    """
    Construct the explicit 4x4 Liouville-space Davies-GKSL superoperator for a two-level system
    coupled to a thermal Ohmic bath (temperature T_PHYS) and verify that the exact stationary
    density matrix rho_ss (L vec(rho_ss) = 0, Tr(rho_ss) = 1) is strictly invariant to bath
    coupling eta and pure dephasing, matching the canonical Gibbs distribution:
        p_upper_gibbs = (g_u * exp(-dE/kBT)) / (1 + g_u * exp(-dE/kBT))
    """
    boltz = math.exp(-delta_e_ev / KBT_EV)
    p_gibbs = (degeneracy_upper * boltz) / (1.0 + degeneracy_upper * boltz)
    omega = delta_e_ev / HBAR_EV_S
    H = np.array([[0.0, 0.0], [0.0, omega]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    sig_m = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # |0><1|
    sig_p = sig_m.T                                            # |1><0|
    sig_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)

    def dissipator(J):
        JdJ = J.conj().T @ J
        return np.kron(J.conj(), J) - 0.5 * (np.kron(I2, JdJ) + np.kron(JdJ.T, I2))

    max_rel_dev = 0.0
    max_coherence = 0.0
    max_gibbs_residual = 0.0
    for eta in eta_vals:
        gamma_down = eta * 1e12
        gamma_up = gamma_down * degeneracy_upper * boltz
        gamma_phi = dephasing_scale * gamma_down
        L = -1j * (np.kron(I2, H) - np.kron(H.T, I2))
        L += gamma_down * dissipator(sig_m)
        L += gamma_up * dissipator(sig_p)
        L += gamma_phi * dissipator(sig_z)

        # Direct verification that canonical Gibbs state lies in kernel of L: ||L vec(rho_G)|| / ||L||
        rho_g = np.array([[1.0 - p_gibbs, 0.0], [0.0, p_gibbs]], dtype=complex)
        res_g = float(np.linalg.norm(L @ rho_g.reshape(-1, order="F")) / max(np.linalg.norm(L), 1e-30))
        max_gibbs_residual = max(max_gibbs_residual, res_g)

        # For numerically resolvable gaps (p_gibbs > 1e-15), solve linear stationary system directly
        if p_gibbs > 1e-15:
            A = L.copy()
            # Replace first row with trace normalization Tr(rho) = rho_00 + rho_11 = 1
            A[0, :] = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex)
            rhs = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
            rho_ss = linalg.solve(A, rhs).reshape((2, 2), order="F")
            p_ss = float(np.real(rho_ss[1, 1]))
            coh = float(abs(rho_ss[0, 1]))
            max_rel_dev = max(max_rel_dev, abs(p_ss - p_gibbs) / p_gibbs)
            max_coherence = max(max_coherence, coh)

    return {
        "delta_E_eV": delta_e_ev,
        "degeneracy_upper": degeneracy_upper,
        "boltzmann_sublevel": boltz,
        "P_gibbs": p_gibbs,
        "max_rel_dev_4x4_GKSL": max_rel_dev,
        "max_offdiag_coherence": max_coherence,
        "max_gibbs_kernel_residual": max_gibbs_residual,
    }


def section_1_energy_and_relaxation_hierarchy():
    """Quantify closed-shell invariance, Fe-S picosecond collapse, and G•+ exclusion."""
    delta_st_ev = 3.50
    boltz_sublevel = math.exp(-delta_st_ev / KBT_EV)
    p_triplet_3fold = 3.0 * boltz_sublevel / (1.0 + 3.0 * boltz_sublevel)
    b0_t = 50.0e-6  # 50 uT geomagnetic field
    ez_ev = G_E * MU_B_EV_T * b0_t
    t_larmor_ns = (2.0 * math.pi / (GAMMA_E * b0_t)) * 1e9  # ~713.65 ns

    # Explicit 4x4 Liouville-space Davies-GKSL verification for both tautomer and B-DNA
    gksl_taut = solve_davies_gksl_2level(0.386, degeneracy_upper=1)
    gksl_bdna = solve_davies_gksl_2level(delta_st_ev, degeneracy_upper=3)

    rows = [
        {
            "system": "Closed-shell B-DNA (S=0 -> S=1)",
            "category": "Closed-shell duplex",
            "energy_scale_eV": delta_st_ev,
            "E_over_kBT": delta_st_ev / KBT_EV,
            "tau_coh_s": 1e-13,
            "tau_over_TL_50uT": 1e-13 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": False,
            "physical_verdict": f"Thermally forbidden (per-sublevel={boltz_sublevel:.3e}, 3-fold P_T={p_triplet_3fold:.3e}); Davies-GKSL invariant",
        },
        {
            "system": "Mitochondrial [2Fe-2S]/[4Fe-4S] clusters",
            "category": "Transition metal",
            "energy_scale_eV": 0.0558,  # ~450 cm^-1 SOC
            "E_over_kBT": 0.0558 / KBT_EV,
            "tau_coh_s": 5e-12,
            "tau_over_TL_50uT": 5e-12 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": False,
            "physical_verdict": "Orbach/Raman T1,T2 ~ 1-10 ps (1e5x faster than T_L); spin-coherence wipeout",
        },
        {
            "system": "Direct radiolytic DNA G•+ radical cation",
            "category": "DNA radiolytic cation (excluded)",
            "energy_scale_eV": 1.16e-7,
            "E_over_kBT": 1.16e-7 / KBT_EV,
            "tau_coh_s": 1e-11,  # ps purine-stack hole hopping; ~300 ns deprotonation to G(-H)•
            "tau_over_TL_50uT": 1e-11 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": False,
            "physical_verdict": "EXCLUDED: ps purine hole hopping & ~300 ns deprotonation; no stable geminate partner",
        },
        {
            "system": "Free aqueous superoxide (O2•-)",
            "category": "Aqueous ROS",
            "energy_scale_eV": 1.16e-7,
            "E_over_kBT": 1.16e-7 / KBT_EV,
            "tau_coh_s": 1e-9,
            "tau_over_TL_50uT": 1e-9 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": False,
            "physical_verdict": "Degenerate 2Pi_g spin-rotation relaxation (~1 ns << T_L) unless protein-cleft bound",
        },
        {
            "system": "Geomagnetic Larmor precession (50 uT)",
            "category": "Reference timescale",
            "energy_scale_eV": ez_ev,
            "E_over_kBT": ez_ev / KBT_EV,
            "tau_coh_s": t_larmor_ns * 1e-9,
            "tau_over_TL_50uT": 1.0,
            "magnetosensitive_50uT": True,
            "physical_verdict": f"T_L = {t_larmor_ns:.1f} ns; characteristic Larmor scale (smooth roll-off; partial MFE at 500 ns)",
        },
        {
            "system": "Cryptochrome [FAD•- ... TrpH•+]",
            "category": "Light-atom organic RP",
            "energy_scale_eV": 1.16e-7,
            "E_over_kBT": 1.16e-7 / KBT_EV,
            "tau_coh_s": 2e-6,
            "tau_over_TL_50uT": 2e-6 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": True,
            "physical_verdict": "Viable spin coherence (0.5-5 us, r>15 A); downstream ROS signaling antioxidant-bounded",
        },
        {
            "system": "Semiquinone-Ascorbyl [SQ•- ... Asc•-]",
            "category": "Light-atom organic RP",
            "energy_scale_eV": 2.32e-8,
            "E_over_kBT": 2.32e-8 / KBT_EV,
            "tau_coh_s": 3e-6,
            "tau_over_TL_50uT": 3e-6 / (t_larmor_ns * 1e-9),
            "magnetosensitive_50uT": True,
            "physical_verdict": "Viable spin coherence (0.5-10 us); requires chromatin proximity for epigenetic effect",
        },
        {
            "system": "Replicative 3'-OH PCPT tunneling",
            "category": "Intracellular enzymatic",
            "energy_scale_eV": 0.650,
            "E_over_kBT": 0.650 / KBT_EV,
            "tau_coh_s": 1e-13,
            "tau_over_TL_50uT": np.nan,
            "magnetosensitive_50uT": False,
            "physical_verdict": "Deterministic nuclear quantum tunneling (non-magnetic, dNTP-driven positive control)",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DATA / "m1_energy_relaxation_hierarchy.csv", index=False)
    return {
        "kBT_eV": KBT_EV,
        "delta_ST_eV": delta_st_ev,
        "delta_ST_kBT": delta_st_ev / KBT_EV,
        "boltzmann_sublevel": boltz_sublevel,
        "P_triplet_3fold": p_triplet_3fold,
        "Zeeman_50uT_eV": ez_ev,
        "Zeeman_50uT_kBT": ez_ev / KBT_EV,
        "T_Larmor_50uT_ns": t_larmor_ns,
        "GKSL_tautomer_4x4": gksl_taut,
        "GKSL_bdna_4x4": gksl_bdna,
    }


def build_spin_ops_1nuc(I_spin=1.0):
    """Build electron (S1=1/2, S2=1/2) + one nuclear spin (I=1 for 14N or 1/2 for 1H) operators."""
    sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
    sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    id2 = np.eye(2, dtype=complex)

    if I_spin == 1.0:
        ix = (1.0 / math.sqrt(2.0)) * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex)
        iy = (1.0 / math.sqrt(2.0)) * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex)
        iz = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=complex)
        idn = np.eye(3, dtype=complex)
    else:
        ix, iy, iz, idn = sx, sy, sz, id2

    def kron3(a, b, c):
        return np.kron(np.kron(a, b), c)

    S1 = [kron3(op, id2, idn) for op in (sx, sy, sz)]
    S2 = [kron3(id2, op, idn) for op in (sx, sy, sz)]
    In = [kron3(id2, id2, op) for op in (ix, iy, iz)]

    dim = 4 * idn.shape[0]
    Id = np.eye(dim, dtype=complex)
    s1_dot_s2 = S1[0] @ S2[0] + S1[1] @ S2[1] + S1[2] @ S2[2]
    P_S = 0.25 * Id - s1_dot_s2
    P_T = 0.75 * Id + s1_dot_s2
    return S1, S2, In, P_S, P_T, Id


def solve_sle_triplet_yield(B_uT, theta_rad, A_mT, k_S, k_T, tau_coh_s, S1, S2, In, P_S, P_T, Id):
    """
    Solve exact steady-state time-integrated Haberkorn Stochastic Liouville Equation:
        -L * rho_bar = rho(0),  rho(0) = P_S / Tr(P_S)
        Phi_T = k_T * Tr(P_T * rho_bar),  Phi_S = k_S * Tr(P_S * rho_bar)
    All frequencies in rad/s.
    """
    dim = Id.shape[0]
    B_T = B_uT * 1e-6
    bx = B_T * math.sin(theta_rad)
    bz = B_T * math.cos(theta_rad)
    H = GAMMA_E * (bx * (S1[0] + S2[0]) + bz * (S1[2] + S2[2]))
    ax, ay, az = [a * 1e-3 * GAMMA_E for a in A_mT]
    H = H + ax * (S1[0] @ In[0]) + ay * (S1[1] @ In[1]) + az * (S1[2] @ In[2])

    L = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    L -= 0.5 * k_S * (np.kron(Id, P_S) + np.kron(P_S.T, Id))
    L -= 0.5 * k_T * (np.kron(Id, P_T) + np.kron(P_T.T, Id))

    if tau_coh_s is not None and math.isfinite(tau_coh_s):
        r_jump = 0.75 / tau_coh_s
        for S_vec in (S1, S2):
            for op in S_vec:
                sig = 2.0 * op
                L += (r_jump / 3.0) * (np.kron(sig.T, sig) - np.kron(Id, Id))

    rho0 = P_S / np.trace(P_S)
    rho_bar_vec = linalg.solve(-L, rho0.reshape(-1, order="F"))
    rho_bar = rho_bar_vec.reshape((dim, dim), order="F")
    phi_T = float(np.real(k_T * np.trace(P_T @ rho_bar)))
    phi_S = float(np.real(k_S * np.trace(P_S @ rho_bar)))
    return phi_T, phi_S


def section_2_sle_radical_pair_simulations():
    """Run exact Haberkorn SLE across B in [0, 100] uT and tau_coh from 10 ps (Fe-S) to 5 us (organic RP)."""
    S1_n, S2_n, In_n, PS_n, PT_n, Id_n = build_spin_ops_1nuc(I_spin=1.0)
    A_fad_N5 = [-0.09, -0.09, 1.75]  # mT (standard FAD N5 axial tensor)
    k_S_cry, k_T_cry = 1.0e6, 1.0e6  # 1 us^-1

    S1_h, S2_h, In_h, PS_h, PT_h, Id_h = build_spin_ops_1nuc(I_spin=0.5)
    A_sq_asc = [0.25, 0.25, 0.25]  # mT
    k_S_sq, k_T_sq = 5.0e5, 5.0e5

    # Powder quadrature over cos(theta) in [0, 1] (12-point Gauss-Legendre; verify vs 6-point & 24-point)
    def get_quad(n_pts):
        mu, wt = np.polynomial.legendre.leggauss(n_pts)
        return np.arccos(0.5 * (mu + 1.0)), 0.5 * wt

    thetas, mu_wts = get_quad(12)

    # Angular convergence check at B=50 uT, tau=5 us (strictest regime)
    def powder_pt(B_val, tau_val, n_pts):
        th_q, wt_q = get_quad(n_pts)
        tot = 0.0
        for th, wt in zip(th_q, wt_q):
            pT, _ = solve_sle_triplet_yield(B_val, th, A_fad_N5, k_S_cry, k_T_cry, tau_val, S1_n, S2_n, In_n, PS_n, PT_n, Id_n)
            tot += wt * pT
        return tot

    pt_q6 = powder_pt(50.0, 5e-6, 6)
    pt_q12 = powder_pt(50.0, 5e-6, 12)
    pt_q24 = powder_pt(50.0, 5e-6, 24)
    quad_conv_diff = abs(pt_q12 - pt_q24)

    B_grid = [0.0, 0.05, 1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 75.0, 100.0]
    tau_grid = [
        ("Fe-S (10 ps)", 1e-11),
        ("Aqueous O2•- (1 ns)", 1e-9),
        ("Fast RP (100 ns)", 1e-7),
        ("Intermediate RP (500 ns)", 5e-7),
        ("Organic RP (1 us)", 1e-6),
        ("Organic RP (2 us)", 2e-6),
        ("Organic RP (5 us)", 5e-6),
    ]

    records = []
    max_prob_cons_err = 0.0
    for label, tau_s in tau_grid:
        for B in B_grid:
            pt_cry, ps_cry = 0.0, 0.0
            for th, wt in zip(thetas, mu_wts):
                pT, pS = solve_sle_triplet_yield(B, th, A_fad_N5, k_S_cry, k_T_cry, tau_s, S1_n, S2_n, In_n, PS_n, PT_n, Id_n)
                pt_cry += wt * pT
                ps_cry += wt * pS
                max_prob_cons_err = max(max_prob_cons_err, abs(pT + pS - 1.0))
            pt_sq, ps_sq = solve_sle_triplet_yield(B, 0.0, A_sq_asc, k_S_sq, k_T_sq, tau_s, S1_h, S2_h, In_h, PS_h, PT_h, Id_h)
            max_prob_cons_err = max(max_prob_cons_err, abs(pt_sq + ps_sq - 1.0))
            records.append({
                "regime_label": label,
                "tau_coh_s": tau_s,
                "B_uT": B,
                "Phi_T_FAD_TrpH": pt_cry,
                "Phi_T_SQ_Asc": pt_sq,
            })

    df_sle = pd.DataFrame(records)
    summary_rows = []
    for label, tau_s in tau_grid:
        sub = df_sle[df_sle["regime_label"] == label].set_index("B_uT")
        for sys_col, sys_name in [("Phi_T_FAD_TrpH", "Cryptochrome [FAD•-...TrpH•+]"), ("Phi_T_SQ_Asc", "Semiquinone-Ascorbyl [SQ•-...Asc•-]")]:
            p0 = sub.loc[0.0, sys_col]
            p30 = sub.loc[30.0, sys_col]
            p50 = sub.loc[50.0, sys_col]
            d_hypo_vs_geo = p50 - p0
            # Normalized relative to terrestrial reference Phi_T(50 uT)
            rel_pct = 100.0 * d_hypo_vs_geo / p50
            d_leo_vs_geo = p30 - p50
            summary_rows.append({
                "system": sys_name,
                "regime_label": label,
                "tau_coh_s": tau_s,
                "Phi_T_0uT_HMF": p0,
                "Phi_T_30uT_LEO": p30,
                "Phi_T_50uT_Geo": p50,
                "Delta_Phi_T_Geo_minus_HMF": d_hypo_vs_geo,
                "Rel_MFE_Geo_vs_HMF_pct": rel_pct,
                "Delta_Phi_T_LEO_minus_Geo": d_leo_vs_geo,
                "Rel_MFE_LEO_vs_Geo_pct": 100.0 * d_leo_vs_geo / p50,
            })

    df_sum = pd.DataFrame(summary_rows)
    df_sle.to_csv(OUT_DATA / "m1_sle_field_sweep.csv", index=False)
    df_sum.to_csv(OUT_DATA / "m1_sle_mfe_summary.csv", index=False)
    sle_diagnostics = {
        "max_prob_conservation_err": max_prob_cons_err,
        "quad_6_vs_12_diff": abs(pt_q6 - pt_q12),
        "quad_12_vs_24_diff": quad_conv_diff,
        "rel_mfe_definition": "100 * (Phi_T(50 uT) - Phi_T(0 uT)) / Phi_T(50 uT)",
    }
    return df_sum, sle_diagnostics


def section_3_antioxidant_reaction_diffusion_buffering():
    """
    3D spherical steady-state reaction-diffusion model testing whether physiological
    intracellular antioxidants (GSH 2-10 mM, SOD, catalase, peroxiredoxin-2/GPx)
    extinguish weak-field radical-pair Delta_Phi_T -> ROS -> 8-oxoG -> OGG1-TET1 signaling.
    Computes exact continuous root r_crit via bisection and exact continuous linear-superposition
    source count needed at 1 um to reach 1% of basal H2O2 (0.05 nM).
    """
    D_O2m = 2.0e-9      # m^2/s
    D_H2O2 = 1.5e-9     # m^2/s
    D_OH = 2.3e-9       # m^2/s

    k_SOD_eff = 10e-6 * 2.0e9  # 2.0e4 s^-1
    lam_O2m_nm = math.sqrt(D_O2m / k_SOD_eff) * 1e9  # ~316.2 nm

    antiox_scenarios = [
        ("Low buffering (2 mM GSH, 10 uM Prx)", 10e-6 * 2e7 + 1e-6 * 5e7 + 0.5e-6 * 1.7e7),
        ("Physiological (5 mM GSH, 30 uM Prx)", 30e-6 * 4e7 + 2e-6 * 5e7 + 1.0e-6 * 1.7e7),
        ("High buffering (10 mM GSH, 50 uM Prx)", 50e-6 * 1e8 + 4e-6 * 5e7 + 2.0e-6 * 1.7e7),
    ]

    k_OH_eff_5mM_GSH = 5e-3 * 1.4e10 + 1.0e8  # 1.7e8 s^-1
    lam_OH_nm = math.sqrt(D_OH / k_OH_eff_5mM_GSH) * 1e9  # ~3.68 nm

    H2O2_basal_M = 5.0e-9
    detect_floor_nM = 0.01 * H2O2_basal_M * 1e9  # 0.05 nM

    a_m = 1.0e-9  # 1 nm source radius
    r_nm_grid = np.geomspace(1.0, 5000.0, 120)

    flux_cases = [
        ("Single RP (Delta_Q=2.5 s^-1)", 2.5),
        ("Cluster 100 RPs (Delta_Q=250 s^-1)", 250.0),
        ("Extreme 10^4 RPs (Delta_Q=2.5e4 s^-1)", 2.5e4),
    ]

    rows = []
    crit_summary = []
    for sc_name, k_eff in antiox_scenarios:
        lam_m = math.sqrt(D_H2O2 / k_eff)
        lam_nm = lam_m * 1e9
        for fl_name, dQ_mol_s in flux_cases:
            dQ_moles_s = dQ_mol_s / N_AVOGADRO

            def eval_c_nM(r_nm_val):
                rm = r_nm_val * 1e-9
                c_mol_m3 = (dQ_moles_s / (4.0 * math.pi * D_H2O2 * rm)) * math.exp(-(rm - a_m) / lam_m) / (1.0 + a_m / lam_m)
                return (c_mol_m3 / 1000.0) * 1e9

            # Exact continuous root r_crit where eval_c_nM(r) == 0.05 nM via bisection
            if eval_c_nM(1.0) < detect_floor_nM:
                r_crit_exact_nm = 0.0
            else:
                lo, hi = 1.0, 1.0e6
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    if eval_c_nM(mid) >= detect_floor_nM:
                        lo = mid
                    else:
                        hi = mid
                r_crit_exact_nm = 0.5 * (lo + hi)

            for r_nm in r_nm_grid:
                c_nM = eval_c_nM(r_nm)
                rows.append({
                    "antioxidant_scenario": sc_name,
                    "k_eff_H2O2_s_inv": k_eff,
                    "lambda_H2O2_nm": lam_nm,
                    "flux_case": fl_name,
                    "Delta_Q_molecules_s": dQ_mol_s,
                    "radius_nm": r_nm,
                    "Delta_H2O2_nM": c_nM,
                    "pct_of_5nM_basal": 100.0 * c_nM / 5.0,
                })

            c1 = eval_c_nM(1.0)
            c10 = eval_c_nM(10.0)
            c1000 = eval_c_nM(1000.0)
            # Continuous linear-superposition count of equivalent sources needed at 1 um to hit 0.05 nM
            eq_sources_1um = int(math.ceil(detect_floor_nM / max(c1000, 1e-30)))
            crit_summary.append({
                "antioxidant_scenario": sc_name,
                "k_eff_H2O2_s_inv": k_eff,
                "lambda_H2O2_nm": round(lam_nm, 2),
                "lambda_O2m_nm": round(lam_O2m_nm, 1),
                "lambda_OH_5mM_GSH_nm": round(lam_OH_nm, 2),
                "flux_case": fl_name,
                "Delta_H2O2_at_1nm_nM": c1,
                "Delta_H2O2_at_10nm_nM": c10,
                "Delta_H2O2_at_1000nm_nM": c1000,
                "pct_basal_at_1um": 100.0 * c1000 / 5.0,
                "r_crit_1pct_basal_nm": round(r_crit_exact_nm, 3),
                "equivalent_sources_for_1pct_at_1um": eq_sources_1um,
                "cytosol_to_nucleus_viable": c1000 >= detect_floor_nM,
            })

    pd.DataFrame(rows).to_csv(OUT_DATA / "m1_antioxidant_buffering_profiles.csv", index=False)
    df_crit = pd.DataFrame(crit_summary)
    df_crit.to_csv(OUT_DATA / "m1_antioxidant_buffering_summary.csv", index=False)
    return df_crit


def eckart_kappa(V_f_eV, V_r_eV, nu_imag_cm1, mass_amu=1.007825, T=T_PHYS, return_diagnostics=False):
    """
    Adaptive Gauss-Kronrod quadrature (scipy.integrate.quad) of 1D asymmetric Eckart
    barrier tunneling transmission factor kappa, cross-checked against 64-point Gauss-Legendre.
    """
    eV_to_J = 1.602176634e-19
    amu_to_kg = 1.66053906660e-27
    h_J_s = 6.62607015e-34
    hbar = h_J_s / (2.0 * math.pi)
    kB_J_K = 1.380649e-23

    V1 = V_f_eV * eV_to_J
    V2 = V_r_eV * eV_to_J
    nu_s = nu_imag_cm1 * C_CM_S
    m = mass_amu * amu_to_kg

    beta = 1.0 / (kB_J_K * T)
    E_min = max(0.0, V1 - V2)
    E_max = V1 + 30.0 * kB_J_K * T

    L = (1.0 / nu_s) * math.sqrt(2.0 * V1 * V2 / m) / (math.sqrt(V1) + math.sqrt(V2))
    B_pot = (math.sqrt(V1) + math.sqrt(V2)) ** 2
    disc = (2.0 * m * B_pot * L * L) / (hbar * hbar) - math.pi ** 2

    def integrand_vec(E_arr):
        two_pi_a = (L / hbar) * np.sqrt(2.0 * m * np.maximum(E_arr, 0.0))
        two_pi_b = (L / hbar) * np.sqrt(2.0 * m * np.maximum(E_arr - V1 + V2, 0.0))
        if disc >= 0:
            two_pi_d = math.sqrt(disc)
            apb = two_pi_a + two_pi_b
            amb = np.abs(two_pi_a - two_pi_b)
            m_arg = np.maximum(apb, two_pi_d)
            num = np.exp(apb - m_arg) + np.exp(-apb - m_arg) - np.exp(amb - m_arg) - np.exp(-amb - m_arg)
            den = np.exp(apb - m_arg) + np.exp(-apb - m_arg) + np.exp(two_pi_d - m_arg) + np.exp(-two_pi_d - m_arg)
            T_E = np.clip(num / den, 0.0, 1.0)
        else:
            delta = math.sqrt(-disc)
            apb = two_pi_a + two_pi_b
            amb = np.abs(two_pi_a - two_pi_b)
            T_E = np.clip((np.cosh(apb) - np.cosh(amb)) / (np.cosh(apb) + math.cos(delta)), 0.0, 1.0)
        return T_E * np.exp(-beta * (E_arr - V1)) * beta

    # Primary: adaptive Gauss-Kronrod (quad) split cleanly at E = V1
    f_scalar = lambda e: float(integrand_vec(np.array([e]))[0])
    q1, err1 = integrate.quad(f_scalar, E_min, V1, epsabs=1e-12, epsrel=1e-11, limit=200)
    q2, err2 = integrate.quad(f_scalar, V1, E_max, epsabs=1e-12, epsrel=1e-11, limit=200)
    kappa_quad = float(q1 + q2)

    if not return_diagnostics:
        return kappa_quad

    # Cross-check: 64-point Gauss-Legendre on [E_min, V1] and [V1, V1 + 25*kBT]
    pts, wts = np.polynomial.legendre.leggauss(64)
    e1 = 0.5 * (V1 - E_min) * pts + 0.5 * (V1 + E_min)
    w1 = 0.5 * (V1 - E_min) * wts
    e2 = 0.5 * (V1 + 25.0 * kB_J_K * T - V1) * pts + 0.5 * (2.0 * V1 + 25.0 * kB_J_K * T)
    w2 = 0.5 * (25.0 * kB_J_K * T) * wts
    kappa_gl64 = float(np.sum(w1 * integrand_vec(e1)) + np.sum(w2 * integrand_vec(e2)))
    rel_diff = abs(kappa_quad - kappa_gl64) / max(kappa_quad, 1e-30)
    return kappa_quad, float(err1 + err2), rel_diff


def section_4_pcpt_and_pdb_structural_anchor():
    """Calibrate Eckart 3'-OH PCPT tunneling and audit all 5 RCSB PDB structures unpacking altLocs."""
    V_f, V_r = 0.65, 0.75
    dZPE = 0.036  # eV
    C_f = 2.0
    pcpt_rows = []
    max_gl_diff = 0.0
    for nu_H in [700.0, 800.0, 900.0, 1000.0, 1100.0]:
        nu_D = nu_H / math.sqrt(2.014102 / 1.007825)
        kH, _, rd_h = eckart_kappa(V_f, V_r, nu_H, mass_amu=1.007825, return_diagnostics=True)
        kD, _, rd_d = eckart_kappa(V_f, V_r, nu_D, mass_amu=2.014102, return_diagnostics=True)
        max_gl_diff = max(max_gl_diff, rd_h, rd_d)
        kie_zpe = math.exp(dZPE / KBT_EV)
        kie_int = kie_zpe * (kH / kD)
        kie_obs = (kie_int + C_f) / (1.0 + C_f)
        pcpt_rows.append({
            "nu_imag_H_cm1": nu_H,
            "kappa_H": round(kH, 4),
            "kappa_D": round(kD, 4),
            "KIE_int": round(kie_int, 4),
            "KIE_obs_Cf2": round(kie_obs, 4),
        })
    df_pcpt = pd.DataFrame(pcpt_rows)
    df_pcpt.to_csv(OUT_DATA / "m1_eckart_pcpt_calibration.csv", index=False)

    strain_rows = []
    nu0 = 900.0
    kH0 = eckart_kappa(V_f, V_r, nu0, 1.007825)
    d0 = 0.42
    for dR in [0.00, 0.01, 0.02, 0.03, 0.04, 0.05]:
        nu_eff = nu0 * (d0 / (d0 - dR))
        kH_eff = eckart_kappa(V_f, V_r, nu_eff, 1.007825)
        strain_rows.append({
            "Delta_RDA_A": dR,
            "nu_eff_cm1": round(nu_eff, 1),
            "kappa_H_strained": round(kH_eff, 4),
            "kappa_fold": round(kH_eff / kH0, 4),
        })
    df_strain = pd.DataFrame(strain_rows)
    df_strain.to_csv(OUT_DATA / "m1_pcpt_strain_coupling.csv", index=False)

    parser = MMCIFParser(QUIET=True)
    pdb_specs = [
        ("3NCI", "RB69 gp43 (B-fam.)", [411, 623], "Ternary X-ray"),
        ("3IAY", "S. cerevisiae Pol delta", [608, 764], "Ternary X-ray"),
        ("6TNY", "H. sapiens Pol delta-PCNA", [602, 757], "Ternary cryo-EM (3.2 A)"),
        ("1LV5", "G. stearoth. Pol I", [653, 830], "Ternary X-ray"),
        ("2HQA", "E. coli Pol III alpha (apo)", [401, 403, 555], "Apo X-ray (DNA-free control)"),
    ]

    def get_conformer_atoms(res):
        unpacked = res.get_unpacked_list()
        alts = sorted(set(a.get_altloc() for a in unpacked if a.get_altloc() not in (" ", "")))
        if not alts:
            return {" ": [a for a in unpacked if a.element != "H"]}
        out = {}
        for alt in alts:
            out[alt] = [a for a in unpacked if a.element != "H" and a.get_altloc() in (" ", "", alt)]
        return out

    pdb_rows = []
    for pdb_id, desc, cat_asps, struct_state in pdb_specs:
        cif_path = PDB_DIR / f"{pdb_id}.cif"
        struct = parser.get_structure(pdb_id, str(cif_path))
        model = next(struct.get_models())
        FREE_NTP = {"DTP", "DCP", "DGP", "DTT", "TTP", "ATP", "GTP", "CTP", "UTP", "DUP", "DCT", "DGT", "DAT", "APC", "AMP", "CMP", "GMP", "TMP", "DTN", "D4P", "0KX", "2DA", "DG3", "DC3", "DT3", "DA3", "D2P", "TP7", "G2P"}
        prot_chains = []
        dna_chains = []
        for ch in model:
            std_res = [r for r in ch if r.id[0] == " "]
            rnames = set(r.get_resname().strip() for r in std_res)
            if rnames & {"DA", "DT", "DG", "DC", "A", "T", "G", "C"} and len(rnames & {"ALA", "GLY", "ASP", "LEU"}) == 0:
                nuc_res = []
                for r in ch:
                    rn = r.get_resname().strip()
                    if r.id[0] == " ":
                        nuc_res.append(r)
                    elif r.id[0].startswith("H_") and rn not in FREE_NTP:
                        atom_names = set(a.get_name() for a in r.get_unpacked_list())
                        if ("C1'" in atom_names and "C3'" in atom_names) and ("PG" not in atom_names and "PB" not in atom_names):
                            nuc_res.append(r)
                if nuc_res:
                    dna_chains.append((ch.id, nuc_res))
            elif len(rnames & {"ALA", "GLY", "ASP", "LEU"}) >= 3:
                asp_ids = set(r.id[1] for r in std_res if r.get_resname().strip() == "ASP")
                if all(a in asp_ids for a in cat_asps):
                    prot_chains.append(ch)

        for pch in prot_chains:
            asp_res = [pch[(" ", aid, " ")] for aid in cat_asps]
            alt_notes = []
            for r in asp_res:
                confs = get_conformer_atoms(r)
                if list(confs.keys()) != [" "]:
                    occs = {k: round(float(np.mean([a.get_occupancy() for a in v if a.get_altloc() == k])), 2) for k, v in confs.items()}
                    alt_notes.append(f"D{r.id[1]}:{occs}")

            c0 = get_conformer_atoms(asp_res[0])
            c1 = get_conformer_atoms(asp_res[1])
            asp_dists = []
            for k0, a0s in c0.items():
                for k1, a1s in c1.items():
                    if k0 != " " and k1 != " " and k0 != k1:
                        continue
                    od0 = [a for a in a0s if a.get_name() in ("OD1", "OD2")]
                    od1 = [a for a in a1s if a.get_name() in ("OD1", "OD2")]
                    if od0 and od1:
                        dmin = min(float(x - y) for x in od0 for y in od1)
                        asp_dists.append(dmin)
            cat_asp_dist = min(asp_dists) if asp_dists else np.nan

            cat_center = np.mean([a.get_coord() for r in asp_res for a in r.get_unpacked_list() if a.get_name() in ("OD1", "OD2")], axis=0)
            dntp_pa_atoms = []
            dntp_residues = []
            for ch in model:
                for r in ch:
                    if r.id[0].startswith("H_"):
                        for a in r.get_unpacked_list():
                            if a.get_name() == "PA" and np.linalg.norm(a.get_coord() - cat_center) < 12.0:
                                dntp_pa_atoms.append((ch.id, r.get_resname().strip(), r.id[1], a))
                                dntp_residues.append(r)

            best_c3_pa = np.nan
            best_nascent_rda = np.nan
            primer_res = None
            min_end_d = 999.0
            for ch_id, d_res in dna_chains:
                term_r = d_res[-1]
                c3_list = [a for a in term_r.get_unpacked_list() if a.get_name() == "C3'"]
                if c3_list:
                    d_cat = min(float(np.linalg.norm(a.get_coord() - cat_center)) for a in c3_list)
                    if d_cat < min_end_d:
                        min_end_d = d_cat
                        primer_res = d_res
                        if d_cat < 10.0 and dntp_pa_atoms:
                            best_c3_pa = min(float(c3 - pa[3]) for c3 in c3_list for pa in dntp_pa_atoms)

            if dntp_residues and min_end_d < 10.0:
                dntp_r = dntp_residues[0]
                dntp_hba = [a for a in dntp_r.get_unpacked_list() if a.get_name() in ("N1", "N2", "N3", "N4", "N6", "O2", "O4", "O6")]
                wc_dists = []
                for ch_id, d_res in dna_chains:
                    if d_res is primer_res:
                        continue
                    for tr in d_res:
                        t_hba = [a for a in tr.get_unpacked_list() if a.get_name() in ("N1", "N2", "N3", "N4", "N6", "O2", "O4", "O6")]
                        if t_hba and dntp_hba:
                            dmin = min(float(a1 - a2) for a1 in dntp_hba for a2 in t_hba)
                            if 2.3 <= dmin <= 3.6:
                                wc_dists.append(dmin)
                if wc_dists:
                    best_nascent_rda = min(wc_dists)

            prox_hb, dist_hb = 0, 0
            basic_atoms = []
            for r in pch:
                if r.id[0] == " " and r.get_resname().strip() in ("ARG", "LYS", "HIS"):
                    for a in r.get_unpacked_list():
                        if a.element == "N" and a.get_name() != "N":
                            basic_atoms.append((r.id[1], r.get_resname().strip(), a))

            asu_dna = []
            for ch_id, d_res in dna_chains:
                c1_coords = [a.get_coord() for r in d_res for a in r.get_unpacked_list() if a.get_name() == "C1'"]
                if c1_coords and min(float(np.linalg.norm(c - cat_center)) for c in c1_coords) < 18.0:
                    asu_dna.append(d_res)

            if primer_res is not None and min_end_d < 10.0:
                counted_pairs = set()
                other_dna = [d for d in asu_dna if d is not primer_res]
                for reg_idx in range(1, 11):
                    if len(primer_res) < reg_idx:
                        break
                    pr = primer_res[-reg_idx]
                    reg_bases = [pr]
                    pr_c1 = [a.get_coord() for a in pr.get_unpacked_list() if a.get_name() == "C1'"]
                    if pr_c1 and other_dna:
                        for od in other_dna:
                            best_mate = min(od, key=lambda r2: min([np.linalg.norm(a.get_coord() - pr_c1[0]) for a in r2.get_unpacked_list() if a.get_name() == "C1'"] or [999.0]))
                            mate_d = min([np.linalg.norm(a.get_coord() - pr_c1[0]) for a in best_mate.get_unpacked_list() if a.get_name() == "C1'"] or [999.0])
                            if mate_d < 13.0:
                                reg_bases.append(best_mate)
                    for br in reg_bases:
                        rn = br.get_resname().strip()
                        mg_names = ("N3",) if rn in ("DA", "DG", "A", "G", "DDA", "DDG") else ("O2",)
                        mg_atoms = [a for a in br.get_unpacked_list() if a.get_name() in mg_names]
                        for b_id, b_rn, ba in basic_atoms:
                            for ma in mg_atoms:
                                if float(ba - ma) <= 3.5:
                                    key = (b_id, br.get_parent().id, br.id[1])
                                    if key not in counted_pairs:
                                        counted_pairs.add(key)
                                        if reg_idx <= 5:
                                            prox_hb += 1
                                        else:
                                            dist_hb += 1
                                        if ba.get_altloc() not in (" ", ""):
                                            alt_notes.append(f"{b_rn}{b_id}(alt {ba.get_altloc()},occ={ba.get_occupancy():.2f})")

            contact_status = (
                "Apo DNA-free control" if not dna_chains
                else ("Proximal contacts detected (<=3.5 A)" if prox_hb > 0 else "None detected <=3.5 A (cryo-EM side-chain uncertainty)")
            )
            pdb_rows.append({
                "pdb_id": pdb_id,
                "complex": desc,
                "structure_state": struct_state,
                "protein_chain": pch.id,
                "catalytic_asps": ",".join(f"D{x}" for x in cat_asps),
                "cat_asp_OD_dist_A": round(cat_asp_dist, 3) if not np.isnan(cat_asp_dist) else np.nan,
                "primer_C3_to_dNTP_Pa_A": round(best_c3_pa, 3) if not np.isnan(best_c3_pa) else np.nan,
                "nascent_WC_RDA_A": round(best_nascent_rda, 3) if not np.isnan(best_nascent_rda) else np.nan,
                "basic_MG_hbonds_n1_to_n5": prox_hb,
                "basic_MG_hbonds_n6_to_n10": dist_hb,
                "contact_status": contact_status,
                "altLoc_notes": "; ".join(sorted(set(alt_notes))) if alt_notes else "single conformer",
            })

    df_pdb = pd.DataFrame(pdb_rows)
    df_pdb.to_csv(OUT_DATA / "m1_pdb_polymerase_audit.csv", index=False)
    return df_pcpt, df_strain, df_pdb, {"eckart_quad_vs_gl64_max_rel_diff": max_gl_diff}


if __name__ == "__main__":
    print("=== MODULE 1: OPEN-QUANTUM SUB-CELLULAR BOUNDARY ===")
    s1 = section_1_energy_and_relaxation_hierarchy()
    print("Section 1 (Closed-shell, 4x4 Davies-GKSL & Larmor):", json.dumps(s1, indent=2))

    df_sle_sum, sle_diag = section_2_sle_radical_pair_simulations()
    print("\nSection 2 (Exact Haberkorn SLE Triplet Yield & MFE):", json.dumps(sle_diag, indent=2))
    print(df_sle_sum[["system", "regime_label", "Phi_T_0uT_HMF", "Phi_T_30uT_LEO", "Phi_T_50uT_Geo", "Rel_MFE_Geo_vs_HMF_pct", "Rel_MFE_LEO_vs_Geo_pct"]].to_string(index=False))

    df_buf = section_3_antioxidant_reaction_diffusion_buffering()
    print("\nSection 3 (3D Reaction-Diffusion Antioxidant Buffering — Phase 0D):")
    print(df_buf[["antioxidant_scenario", "lambda_H2O2_nm", "flux_case", "Delta_H2O2_at_1nm_nM", "Delta_H2O2_at_1000nm_nM", "r_crit_1pct_basal_nm", "equivalent_sources_for_1pct_at_1um", "cytosol_to_nucleus_viable"]].to_string(index=False))

    df_pcpt, df_strain, df_pdb, eck_diag = section_4_pcpt_and_pdb_structural_anchor()
    print("\nSection 4a (Eckart 3'-OH PCPT Calibration — Adaptive Quad):", json.dumps(eck_diag, indent=2))
    print(df_pcpt.to_string(index=False))
    print("\nSection 4b (Active-Site R_DA Strain Coupling):")
    print(df_strain.to_string(index=False))
    print("\nSection 4c (Unpacked-altLoc RCSB PDB Polymerase Audit):")
    print(df_pdb.to_string(index=False))

    with open(OUT_DATA / "m1_summary.json", "w") as f:
        json.dump({"hierarchy": s1, "sle_diagnostics": sle_diag, "eckart_diagnostics": eck_diag}, f, indent=2)
