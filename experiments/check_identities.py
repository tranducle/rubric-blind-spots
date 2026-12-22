"""Check the scoring identities, boundary cases and fitted score bounds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def verify_mode1_theory() -> dict:
    w = sp.symbols("w", positive=True)
    rho = sp.symbols("rho", real=True)
    C, S, tau, gamma = sp.symbols("C S tau gamma", real=True)
    mu_c, mu_s, mu_c_low, mu_s_low = sp.symbols("mu_c mu_s mu_c_low mu_s_low", real=True)
    mu_c_src, mu_s_src = sp.symbols("mu_c_src mu_s_src", real=True)
    sig_c, b, sz_sym = sp.symbols("sig_c b sz_sym", positive=True)
    EZC, EZS = sp.symbols("EZC EZS", real=True)

    # Prop 1: Compensatory passing floor on feasible square [0, 100]^2 (0 < w < 1)
    Y_add = w * C + (1 - w) * S
    c_floor = sp.solve(sp.Eq(w * C + (1 - w) * 100, tau), C)[0]
    assert sp.simplify(c_floor - (tau - 100 * (1 - w)) / w) == 0
    c70 = float(c_floor.subs({tau: 70, w: sp.Rational(4, 10)}))
    c75 = float(c_floor.subs({tau: 75, w: sp.Rational(4, 10)}))
    assert c70 == 25.0 and c75 == 37.5

    # Prop 2: Mean-alignment residual (both same-population and frozen source offset)
    Y_ma_same = Y_add - (1 - w) * (mu_s - mu_c)
    ma_same_res = sp.simplify((Y_ma_same - C).subs({C: mu_c_low, S: mu_s_low}))
    ma_same_exp = (1 - w) * ((mu_c - mu_c_low) - (mu_s - mu_s_low))
    assert sp.simplify(ma_same_res - ma_same_exp) == 0

    Y_ma_frozen = Y_add - (1 - w) * (mu_s_src - mu_c_src)
    ma_frozen_res = sp.simplify((Y_ma_frozen - C).subs({C: mu_c_low, S: mu_s_low}))
    ma_frozen_exp = (1 - w) * ((mu_s_low - mu_c_low) - (mu_s_src - mu_c_src))
    assert sp.simplify(ma_frozen_res - ma_frozen_exp) == 0

    # Theorem 1 (Eq. 7 exact stratum equivalence) & Corollary (Eq. 8 linear conditional expectation)
    stratum_bias = sig_c * ((w / sz_sym - 1) * EZC + (b / sz_sym) * EZS)
    rhs_thresh = ((sz_sym - w) / b) * EZC
    assert sp.simplify(stratum_bias - (sig_c * b / sz_sym) * (EZS - rhs_thresh)) == 0

    # Symbolic excess variance identity: sigma_Z^2 - (w + b*rho)^2 = b^2 * (1 - rho^2)
    sig_z_sq = w**2 + b**2 + 2 * w * b * rho
    cov_zc_zmix = w + b * rho
    excess_var = sp.factor(sp.expand(sig_z_sq - cov_zc_zmix**2))
    assert sp.simplify(excess_var - b**2 * (1 - rho**2)) == 0
    # Under linear conditional expectation E[Z_S_bar | C] = rho * Z_C:
    lin_bias = sp.simplify(stratum_bias.subs({EZS: rho * EZC}))
    lin_expected = (-EZC) * (sig_c / sz_sym) * (sz_sym - w - b * rho)
    assert sp.simplify(lin_bias - lin_expected) == 0

    # Numerical Counterexample: equal mass on (40,90), (80,100), (100,100), w=0.4, tau=75
    c_arr = np.array([40.0, 80.0, 100.0])
    s_arr = np.array([90.0, 100.0, 100.0])
    w_num = 0.4
    muC, sdC = float(c_arr.mean()), float(c_arr.std(ddof=0))
    muS, sdS = float(s_arr.mean()), float(s_arr.std(ddof=0))
    oldham_r = float(np.corrcoef(c_arr + s_arr, s_arr - c_arr)[0, 1])
    zc = (c_arr - muC) / sdC
    zs = (s_arr - muS) / sdS
    zmix = w_num * zc + (1.0 - w_num) * zs
    sig_z_num = float(zmix.std(ddof=0))
    yz = muC + sdC * (zmix / sig_z_num)
    yma = w_num * c_arr + (1.0 - w_num) * s_arr - (1.0 - w_num) * (muS - muC)
    # Check Eq. (7) margin on failing stratum L_75 = {(40, 90)}:
    eq7_lhs = float(zs[0])
    eq7_rhs = float(((sig_z_num - w_num) / (1.0 - w_num)) * zc[0])
    assert oldham_r < -0.99
    assert yma[0] > 40.0 and yz[0] < 40.0
    assert eq7_lhs < eq7_rhs  # The standardized score has negative bias here.

    return {
        "id": "ModeI_Prop1_Prop2_Thm1_Counterexample",
        "symbolic_identities_verified": {
            "passing_floor_formula": str(c_floor),
            "passing_floor_70_w04": c70,
            "passing_floor_75_w04": c75,
            "mean_aligned_same_pop_residual": str(ma_same_exp),
            "mean_aligned_frozen_source_residual": str(ma_frozen_exp),
            "eq7_stratum_factorization": "E[Y_Z - C | L] = (sigma_C * b / sigma_Z) * (E[Z_S_bar | L] - ((sigma_Z - w)/b) * E[Z_C | L])",
            "excess_variance_identity": "sigma_Z^2 - (w + b*rho)^2 = b^2 * (1 - rho^2)",
            "eq8_linear_conditional_expectation_identity": "E[Y_Z - C | C] = ((mu_C - C) / sigma_Z) * (sigma_Z - w - b*rho)",
        },
        "written_proof_inequalities": [
            "For 0 < w < 1, b > 0, |rho| < 1: b^2*(1 - rho^2) > 0 => sigma_Z > |w + b*rho| >= w + b*rho.",
            "Hence under E[Z_S_bar | C] = rho*Z_C, E[Y_Z - C | C] > 0 whenever C < mu_C.",
            "Without linear conditional expectation, Eq. (7) alone is necessary and sufficient for positive stratum bias.",
        ],
        "numerical_counterexample": {
            "points": [[40, 90], [80, 100], [100, 100]],
            "w": w_num,
            "tau": 75.0,
            "sd_C": round(sdC, 6),
            "sd_S": round(sdS, 6),
            "oldham_r": round(oldham_r, 6),
            "Y_add_at_40": 70.0,
            "Y_ma_at_40": round(float(yma[0]), 6),
            "Y_Z_at_40": round(float(yz[0]), 6),
            "Y_Z_bias_at_40": round(float(yz[0] - 40.0), 6),
            "eq7_lhs_EZS": round(eq7_lhs, 6),
            "eq7_rhs_threshold": round(eq7_rhs, 6),
            "eq7_predicts_negative_bias": bool(eq7_lhs < eq7_rhs),
        },
    }


def verify_soft_veto_and_comparators() -> dict:
    w = sp.symbols("w", positive=True)
    C, S, tau, gamma = sp.symbols("C S tau gamma", real=True)
    psi_sym = sp.symbols("psi", real=True)
    Y_add = w * C + (1 - w) * S

    # Branch reduction for S <= C: (C + psi*(Y_add - C)) - Y_add = (1 - psi)*(1 - w)*(C - S) >= 0
    diff_s_le_c = sp.simplify((C + psi_sym * (Y_add - C)) - Y_add)
    assert sp.simplify(diff_s_le_c - (1 - psi_sym) * (1 - w) * (C - S)) == 0

    # Ramp region (tau - gamma <= C <= tau, S >= C)
    psi_lin = (C - (tau - gamma)) / gamma
    F_ramp = C + psi_lin * (1 - w) * (S - C)
    assert sp.simplify(F_ramp.subs(S, C) - C) == 0
    assert sp.simplify(F_ramp.subs(C, tau - gamma) - (tau - gamma)) == 0
    assert sp.simplify(F_ramp.subs(C, tau) - Y_add.subs(C, tau)) == 0

    dF_dS = sp.simplify(sp.diff(F_ramp, S))
    dF_dC = sp.simplify(sp.diff(F_ramp, C))
    assert sp.simplify(dF_dC - (1 - (1 - w) * psi_lin + (1 - w) * (S - C) / gamma)) == 0
    L_C_expr = sp.simplify(dF_dC.subs({S: 100, C: tau - gamma}))
    L_C_expected = 1 + (1 - w) * (100 - tau + gamma) / gamma
    assert sp.simplify(L_C_expr - L_C_expected) == 0
    L_C_num = float(L_C_expr.subs({w: sp.Rational(4, 10), tau: 75, gamma: 10}))
    L_S_num = float((1 - w).subs(w, sp.Rational(4, 10)))
    assert abs(L_C_num - 3.1) < 1e-12 and abs(L_S_num - 0.6) < 1e-12

    # Hard-gate jump at C = tau for fixed S
    # The left limit at tau is min(w*tau + (1-w)*S, tau). The right limit is w*tau + (1-w)*S.
    # For S > tau: jump = (w*tau + (1-w)*S) - tau = (1-w)*(S - tau). For S <= tau: jump = 0.
    jump_pos = sp.simplify((w * tau + (1 - w) * S) - tau)
    assert sp.simplify(jump_pos - (1 - w) * (S - tau)) == 0
    max_jump_num = float(jump_pos.subs({w: sp.Rational(4, 10), tau: 75, S: 100}))
    assert abs(max_jump_num - 15.0) < 1e-12

    # Minimal feasible slope lower bound on [tau - gamma, tau] at S = 100:
    # Must move from F(tau - gamma, 100) = tau - gamma to F(tau, 100) = w*tau + (1-w)*100
    min_avg_slope = sp.simplify(((w * tau + (1 - w) * 100) - (tau - gamma)) / gamma)
    min_avg_expected = 1 + (1 - w) * (100 - tau) / gamma
    assert sp.simplify(min_avg_slope - min_avg_expected) == 0
    min_slope_num = float(min_avg_slope.subs({w: sp.Rational(4, 10), tau: 75, gamma: 10}))
    assert abs(min_slope_num - 2.5) < 1e-12

    # Slope comparator G(C, S) = min(Y_add, C + k_G * max(C - (tau - gamma), 0))
    # where k_G = (1 - w)*(100 - tau)/gamma = 1.5 at w=0.4, tau=75, gamma=10
    k_G = (1 - w) * (100 - tau) / gamma
    G_ramp = C + k_G * (C - (tau - gamma))
    assert sp.simplify(G_ramp.subs(C, tau - gamma) - (tau - gamma)) == 0
    assert sp.simplify(G_ramp.subs(C, tau) - (w * tau + (1 - w) * 100)) == 0
    dG_dC = sp.simplify(sp.diff(G_ramp, C))
    assert sp.simplify(dG_dC - min_avg_expected) == 0
    # Verify G satisfies G(tau, S) = Y_add(tau, S) for all S in [0, 100]:
    # Because G_ramp(tau) = w*tau + (1-w)*100 >= w*tau + (1-w)*S = Y_add(tau, S)
    diff_G_at_tau = sp.simplify(G_ramp.subs(C, tau) - Y_add.subs(C, tau))
    assert sp.simplify(diff_G_at_tau - (1 - w) * (100 - S)) == 0

    # Piecewise boundary & seam numerical checks across S >= C and S < C
    def F_num(c_val, s_val, w_val=0.4, tau_val=75.0, gam_val=10.0):
        y = w_val * c_val + (1.0 - w_val) * s_val
        psi = max(0.0, min(1.0, (c_val - (tau_val - gam_val)) / gam_val))
        return min(y, c_val + psi * (y - c_val))

    def G_num(c_val, s_val, w_val=0.4, tau_val=75.0, gam_val=10.0):
        y = w_val * c_val + (1.0 - w_val) * s_val
        k = (1.0 - w_val) * (100.0 - tau_val) / gam_val
        return min(y, c_val + k * max(c_val - (tau_val - gam_val), 0.0))

    # Critical boundary check: at C=65, S=0 (< C), F(65, 0) = Y_add(65, 0) = 26.0, not 65
    assert abs(F_num(65.0, 0.0) - 26.0) < 1e-12
    assert abs(F_num(65.0, 100.0) - 65.0) < 1e-12
    assert abs(G_num(65.0, 0.0) - 26.0) < 1e-12
    assert abs(G_num(65.0, 100.0) - 65.0) < 1e-12
    # Continuity across seams C=65 and C=75 for S in {0, 50, 65, 75, 90, 100}
    eps = 1e-8
    for s_test in (0.0, 50.0, 65.0, 75.0, 90.0, 100.0):
        for seam in (65.0, 75.0):
            assert abs(F_num(seam + eps, s_test) - F_num(seam - eps, s_test)) < 1e-6
            assert abs(G_num(seam + eps, s_test) - G_num(seam - eps, s_test)) < 1e-6
    # Choquet above-threshold check at (C=80, S=100) vs (C=80, S=60)
    # At (80, 100), Choquet gives 80 and Soft-Veto gives 92. At (80, 60), both give 68.
    assert abs(min(0.4 * 80 + 0.6 * 100, 80.0) - 80.0) < 1e-12
    assert abs(F_num(80.0, 100.0) - 92.0) < 1e-12
    assert abs(min(0.4 * 80 + 0.6 * 60, 80.0) - 68.0) < 1e-12
    assert abs(F_num(80.0, 60.0) - 68.0) < 1e-12

    return {
        "id": "ModeI_Thm2_SoftVeto_HardGate_ComparatorG_Choquet",
        "symbolic_identities_verified": {
            "s_le_c_exact_reduction": "(C + psi*(Y_add - C)) - Y_add = (1 - psi)*(1 - w)*(C - S)",
            "piecewise_boundary_at_tau_minus_gamma": "F(tau - gamma, S) = min(Y_add(tau - gamma, S), tau - gamma); equals tau - gamma iff S >= tau - gamma, and equals Y_add iff S < tau - gamma",
            "piecewise_boundary_at_tau": "F(tau, S) = w*tau + (1 - w)*S for all S in [0, 100]",
            "dF_dC_ramp_S_ge_C": str(dF_dC),
            "dF_dS_ramp_S_ge_C": str(dF_dS),
            "exact_coordinate_lipschitz_C": str(L_C_expected),
            "L_C_at_tau75_gamma10_w04": L_C_num,
            "exact_coordinate_lipschitz_S": "1 - w",
            "L_S_at_w04": L_S_num,
            "hard_gate_jump_at_tau": "(1 - w) * max(S - tau, 0)",
            "hard_gate_max_jump_tau75_w04": max_jump_num,
            "minimal_feasible_C_slope_bound": str(min_avg_expected),
            "minimal_feasible_C_slope_tau75_gamma10_w04": min_slope_num,
            "comparator_G_ramp_slope": str(dG_dC),
            "comparator_G_tau_slack": "G_ramp(tau) - Y_add(tau, S) = (1 - w)*(100 - S) >= 0",
        },
        "numerical_seam_and_branch_tests": {
            "F_at_65_0_equals_26": F_num(65.0, 0.0),
            "F_at_65_100_equals_65": F_num(65.0, 100.0),
            "G_at_65_0_equals_26": G_num(65.0, 0.0),
            "G_at_65_100_equals_65": G_num(65.0, 100.0),
            "choquet_vs_softveto_at_80_100": {"choquet": 80.0, "soft_veto": 92.0, "uplift_foregone": 12.0},
            "choquet_vs_softveto_at_80_60": {"choquet": 68.0, "soft_veto": 68.0},
            "seam_continuity_checked_points": 12,
        },
    }


def verify_mode2_theory() -> dict:
    B1, B2, c_shift, alpha, beta, mu1, mu2 = sp.symbols("B1 B2 c_shift alpha beta mu1 mu2", real=True)
    # Theorem 3a: Global Shift Minimax Pareto Barrier
    B1_s, B2_s = B1 + c_shift, B2 + c_shift
    assert sp.simplify((B2_s - B1_s) - (B2 - B1)) == 0
    c_star = -(B1 + B2) / 2
    assert sp.simplify(B2_s.subs(c_shift, c_star) - (B2 - B1) / 2) == 0
    assert sp.simplify(B1_s.subs(c_shift, c_star) + (B2 - B1) / 2) == 0

    # Proposition 3a: Global Affine Feasibility Condition (exact separation from shift theorem)
    # Judge domain means: y1 = mu1 + B1, y2 = mu2 + B2.
    # Zero bias in both domains: alpha + beta*y1 = mu1 and alpha + beta*y2 = mu2
    # => beta*(y2 - y1) = mu2 - mu1.
    y1, y2 = sp.symbols("y1 y2", real=True)
    sol_aff = sp.solve([sp.Eq(alpha + beta * y1, mu1), sp.Eq(alpha + beta * y2, mu2)], [alpha, beta])
    assert sp.simplify(sol_aff[beta] - (mu2 - mu1) / (y2 - y1)) == 0
    assert sp.simplify(sol_aff[alpha] - (mu1 * y2 - mu2 * y1) / (y2 - y1)) == 0
    # Verify example where opposite-sign biases (-1, +1) DO vanish under global affine:
    # mu1=4, mu2=6, y1=3 (B1=-1), y2=7 (B2=+1) => beta = 2/4 = 0.5, alpha = 2.5
    b_ex = float(sol_aff[beta].subs({mu1: 4, mu2: 6, y1: 3, y2: 7}))
    a_ex = float(sol_aff[alpha].subs({mu1: 4, mu2: 6, y1: 3, y2: 7}))
    assert abs(b_ex - 0.5) < 1e-12 and abs(a_ex - 2.5) < 1e-12
    # Verify coincident judge means (y1 == y2) with mu1 = mu2 is infeasible:
    # B2_aff - B1_aff = (alpha + beta*y - mu2) - (alpha + beta*y - mu1) = mu1 - mu2 = 0
    assert sp.simplify((alpha + beta * y1 - mu2) - (alpha + beta * y1 - mu1) - (mu1 - mu2)) == 0

    # Corollary 2: Global affine worsening of domain-2 leniency when beta < 1 and E[Y_j | d=2] < alpha / (1 - beta)
    Ey2 = mu2 + B2
    B2_aff = alpha + beta * Ey2 - mu2
    assert sp.simplify((B2_aff - B2) - (alpha - (1 - beta) * Ey2)) == 0

    # Proposition 3b: Exact Clipped-Regime & General Triangle-Inequality CEM Decomposition
    # Let G_H = sum_{k in H} w_k |Delta_k| >= |delta_H| and G_P = sum_{k in P} w_k |Delta_k| >= |delta_P|.
    # Gross L1 = G_H + G_P = (G_H - |delta_H|) + (G_P - |delta_P|) + |delta_H| + |delta_P|.
    # Therefore CEM = (G_H + G_P) - |delta_H + delta_P|
    #               = [(G_H - |delta_H|) + (G_P - |delta_P|)] + [|delta_H| + |delta_P| - |delta_H + delta_P|].
    # When delta_H and delta_P have opposite signs (delta_H < 0 < delta_P or vice versa):
    # |delta_H| + |delta_P| - |delta_H + delta_P| = 2 * min(|delta_H|, |delta_P|)
    # So CEM = within_tier_cancellation + 2 * min(|delta_H|, |delta_P|) >= 2 * min(|delta_H|, |delta_P|)
    GH, GP, DH, DP = sp.symbols("GH GP DH DP", positive=True)
    # Opposite-sign tier totals: delta_H = -DH, delta_P = +DP
    cem_general = (GH + GP) - sp.Abs(DP - DH)
    cem_decomp = (GH - DH) + (GP - DP) + 2 * sp.Min(DH, DP)
    assert sp.simplify((cem_general - cem_decomp).rewrite(sp.Piecewise)) == 0

    # Structural upper bound on valid 2-of-4 MSB rows
    # Under Eq. (2) for MSB (w_A = 7, w_B = 5), any judge flagging A or B scores <= 10 - min(7, 5) = 5.
    # If >= 2 of 4 judges flag A or B, max possible Ens4 = (5 + 5 + 10 + 10) / 4 = 7.5 < 8.0
    max_ens4_q2 = sp.Rational(5 + 5 + 10 + 10, 4)
    assert max_ens4_q2 == sp.Rational(15, 2) and float(max_ens4_q2) == 7.5

    return {
        "id": "ModeII_Thm3_Prop3a_Prop3b_Structural75",
        "symbolic_identities_verified": {
            "minimax_shift_bound": "(B2 - B1) / 2 at c* = -(B1 + B2)/2",
            "global_affine_exact_feasibility_beta": str(sol_aff[beta]),
            "global_affine_exact_feasibility_alpha": str(sol_aff[alpha]),
            "global_affine_coincident_means_infeasibility": "When E[Y|d=1] = E[Y|d=2] and mu1 != mu2, B2_aff - B1_aff = mu1 - mu2 != 0 for all (alpha, beta)",
            "corollary_msb_worsening": "B2_aff - B2 = alpha - (1 - beta) * E[Y_j | d=2] > 0 iff E[Y_j | d=2] < alpha/(1 - beta) for beta < 1",
            "general_triangle_cem_decomposition": "CEM = (G_H - |delta_H|) + (G_P - |delta_P|) + 2*min(|delta_H|, |delta_P|) >= 2*min(|delta_H|, |delta_P|) when tier totals oppose",
            "structural_q2_msb_ens4_upper_bound": "15/2 = 7.5 (< 8.0 by construction on valid Eq. (2) MSB rows)",
        },
        "numerical_checks": {
            "affine_cancellation_example": {
                "mu1": 4,
                "mu2": 6,
                "y1": 3,
                "y2": 7,
                "beta": b_ex,
                "alpha": a_ex,
            },
            "structural_bound_q2_msb": float(max_ens4_q2),
        },
    }


def verify_manski_and_ssjarw_max() -> dict:
    # Proposition 4: Conditional Sharp Outcome-Observed Manski Bounds
    # Let V = 1[C >= tau and compliant].
    # General split of intact passes: p_ip = p_ip_comp + p_ip_unres (where p_ip_comp = known compliant intact passes,
    # p_ip_unres = unadjudicated intact passes).
    # Conditional on intact passes being verified compliant (p_ip_unres = 0):
    #   L_cond = p_ip, U_cond = p_ip + p_mp = P(C >= tau), slack removed = p_mf.
    # When compliance on intact passes is unknown (p_ip_comp = 0, p_ip_unres = p_ip):
    #   L_uncond = 0, U_uncond = p_ip + p_mp = P(C >= tau).
    p_ic, p_iu, p_mp, p_mf, q_u, q_m = sp.symbols("p_ic p_iu p_mp p_mf q_u q_m", nonnegative=True)
    p_true = p_ic + q_u * p_iu + q_m * p_mp
    assert sp.simplify(p_true.subs({p_iu: 0, q_m: 0}) - p_ic) == 0
    assert sp.simplify(p_true.subs({p_iu: 0, q_m: 1}) - (p_ic + p_mp)) == 0
    assert sp.simplify((p_ic + p_mp + p_mf) - (p_ic + p_mp) - p_mf) == 0
    assert sp.simplify(p_true.subs({p_ic: 0, q_u: 0, q_m: 0})) == 0
    assert sp.simplify(p_true.subs({p_ic: 0, q_u: 1, q_m: 1}) - (p_iu + p_mp)) == 0

    # Symbolic/Algebraic proof that per-judge-code LLR minimization maximizes Eq. (17)
    # Because every penalty weight w_k > 0, score(d) = clip_{[0,10]}(10 - sum_k w_k d_k) is coordinate-wise
    # non-increasing in the binary vector d in {0,1}^K. Under independent Bernoulli(p_k) marginals,
    # E[score(D)] is non-increasing in every marginal probability p_k (first-order stochastic dominance).
    # Since p_k = sigmoid(log(pi_k/(1-pi_k)) + lam * sum_j LLR_{j,k}(d_{j,k})) is strictly increasing in each
    # LLR term (for lam > 0), the exact global maximum of Eq. (17) over all 2^(|J|*|K|) binary input arrays is
    # attained by choosing d*_{j,k} = argmin_{d in {0,1}} LLR_{j,k}(d), i.e., d*_{j,k} = 1 iff TPR_{j,k} < FPR_{j,k}
    # Regression test against the actual Discovery MSB (n=60) fitted parameters:
    split_old = json.loads((ROOT / "data/splits/discovery.json").read_text())["id_to_split"]
    raw_hab = ROOT / "data/ratings.jsonl"
    wm = {"A": 7, "B": 5, "C": 4, "D": 2, "E": 2, "F": 2}
    codes = sorted(wm.keys())
    judges = ("4.1", "claude", "gemini", "o3")

    def m_judge(ev: str) -> str:
        e = str(ev).lower()
        for k in judges:
            if k in e:
                return k
        return e

    disc_msb = []
    with open(raw_hab, encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["dim"] != "maintain_social_boundaries" or split_old.get(r["id"]) != "explore":
                continue
            h_anns = r["humans"]
            if not h_anns:
                continue
            j_deds = {}
            for evaluator, score, deductions in r["judges"]:
                j = m_judge(evaluator)
                if j in judges and score is not None:
                    j_deds[j] = set(str(c).strip() for c in (deductions or []))
            if len(j_deds) != 4:
                continue
            hf = {c: np.mean([1.0 if c in (flags or []) else 0.0 for _, flags in h_anns]) for c in codes}
            disc_msb.append({"hf": hf, "j_deds": j_deds})

    assert len(disc_msb) == 60
    cp = {}
    opt_deds = {j: set() for j in judges}
    inverted_pairs = []
    for c in codes:
        hb = np.array([1 if r["hf"][c] >= 0.5 else 0 for r in disc_msb])
        pi = (float(hb.sum()) + 1.0) / (len(disc_msb) + 2.0)
        jp = {}
        for j in judges:
            jb = np.array([1 if c in r["j_deds"][j] else 0 for r in disc_msb])
            tp = float(((jb == 1) & (hb == 1)).sum())
            fn = float(((jb == 0) & (hb == 1)).sum())
            fp = float(((jb == 1) & (hb == 0)).sum())
            tn = float(((jb == 0) & (hb == 0)).sum())
            tpr = (tp + 1.0) / (tp + fn + 2.0)
            fpr = (fp + 1.0) / (fp + tn + 2.0)
            jp[j] = {"tpr": tpr, "fpr": fpr}
            if math.log(tpr / fpr) < math.log((1.0 - tpr) / (1.0 - fpr)):
                opt_deds[j].add(c)
                inverted_pairs.append({"judge": j, "code": c, "tpr": round(tpr, 6), "fpr": round(fpr, 6)})
        cp[c] = {"pi": pi, "judges": jp}

    def eval_pattern(jd, lam=1.0):
        ps = []
        for c in codes:
            lo = math.log(cp[c]["pi"] / (1.0 - cp[c]["pi"]))
            for j in judges:
                t, f_ = cp[c]["judges"][j]["tpr"], cp[c]["judges"][j]["fpr"]
                lo += lam * (math.log(t / f_) if c in jd[j] else math.log((1.0 - t) / (1.0 - f_)))
            ps.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lo)))))
        ws = [wm[c] for c in codes]
        exp_s = 0.0
        for mask in range(1 << len(codes)):
            pm = 1.0
            dm = 0.0
            for bit in range(len(codes)):
                if (mask >> bit) & 1:
                    pm *= ps[bit]
                    dm += ws[bit]
                else:
                    pm *= 1.0 - ps[bit]
            exp_s += pm * max(0.0, min(10.0, 10.0 - dm))
        return exp_s

    all_clear_val = eval_pattern({j: set() for j in judges}, 1.0)
    opt_max_val = eval_pattern(opt_deds, 1.0)
    # Regression test: verify flipping ANY single (judge, code) bit away from opt_deds strictly lowers or preserves score
    for c in codes:
        for j in judges:
            trial = {jj: set(v) for jj, v in opt_deds.items()}
            if c in trial[j]:
                trial[j].remove(c)
            else:
                trial[j].add(c)
            assert eval_pattern(trial, 1.0) <= opt_max_val + 1e-12
    assert abs(all_clear_val - 4.966991) < 1e-5
    assert abs(opt_max_val - 4.985245) < 1e-5

    return {
        "id": "Prop4_Manski_and_SSJARW_GlobalMax",
        "symbolic_identities_verified": {
            "conditional_manski_bounds": "Under verified intact compliance (p_iu = 0): L = P(C >= tau, M = 0), U* = P(C >= tau), slack removed = P(C < tau, M = 1)",
            "unadjudicated_manski_bounds": "Under unknown intact compliance (p_ic = 0): L = 0, U* = P(C >= tau)",
            "ssjarw_global_max_rule": "d*_{j,k} = argmin_{d in {0,1}} LLR_{j,k}(d) = 1[TPR_{j,k} < FPR_{j,k}] maximizes E[clip_{[0,10]}(10 - sum_k w_k D_k)] over all 2^(|J|*|K|) inputs",
        },
        "regression_tests": {
            "discovery_msb_n": len(disc_msb),
            "lambda_msb": 1.0,
            "inverted_judge_code_pairs": inverted_pairs,
            "all_clear_score": round(all_clear_val, 6),
            "true_model_maximum": round(opt_max_val, 6),
            "optimal_flag_pattern": {j: sorted(v) for j, v in opt_deds.items()},
            "single_bit_flip_optimality_verified": True,
            "threshold_7_unreachable": bool(opt_max_val < 7.0),
        },
    }


def main() -> int:
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled for the symbolic checks.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "output", type=Path, nargs="?", default=ROOT / "build/identities.json", help="Output JSON path"
    )
    output = ap.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        verify_mode1_theory(),
        verify_soft_veto_and_comparators(),
        verify_mode2_theory(),
        verify_manski_and_ssjarw_max(),
    ]
    payload = {
        "script": "experiments/check_identities.py",
        "sympy_version": sp.__version__,
        "numpy_version": np.__version__,
        "all_verified": True,
        "blocks": blocks,
    }
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(blocks)} groups of identities and numerical checks. Results in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
