"""Rebuild the plotted series for Figures 2 through 6."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def write_csv(folder: Path, name: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> Path:
    out = folder / name
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out


def export_all(folder: Path, data: Dict[str, Any]) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    cs = data["collabskill"]["stages"]
    hab = data["humanagencybench"]["stages"]

    # Fig 2a: CollabSkill worker-disjoint holdouts & linear residuals (unrounded single-pass)
    stage_meta = [
        ("explore", 3, "Explore (n=148)"),
        ("replicate", 2, "Replicate (n=109)"),
        ("confirm_reserve", 1, "Confirm Res. (n=118)"),
        ("full_375", 0, "Full Corpus (n=375)"),
    ]
    rows_2a = []
    for st, row_idx, label in stage_meta:
        eb = cs[st]["boot_2000"]
        r_old = cs[st]["oldham_session_pearson"]["r"]
        rec = {"row": row_idx, "stage": label, "r_oldham": f"{r_old:.2f}"}
        for key, pref in (("pad_pub", "pad"), ("ma_frozen_low", "ma"), ("z4_low_restd", "z")):
            s, lo, hi = eb[key]["sample"], eb[key]["lo"], eb[key]["hi"]
            rec[f"{pref}_val"] = f"{s:.3f}"
            rec[f"{pref}_lo"] = f"{max(0.0, s - lo):.3f}"
            rec[f"{pref}_hi"] = f"{max(0.0, hi - s):.3f}"
            rec[f"{pref}_lbl"] = f"{s:+.1f}"
        rows_2a.append(rec)
    paths["fig2a"] = write_csv(
        folder,
        "fig2a_collabskill_holdouts.csv",
        [
            "row",
            "stage",
            "r_oldham",
            "pad_val",
            "pad_lo",
            "pad_hi",
            "pad_lbl",
            "ma_val",
            "ma_lo",
            "ma_hi",
            "ma_lbl",
            "z_val",
            "z_lo",
            "z_hi",
            "z_lbl",
        ],
        rows_2a,
    )

    # Fig 2b: CollabSkill correctness bins (with explicit n=86, 33, 12, 43, 201 )
    rows_2b = []
    for idx, b in enumerate(cs["full_375"]["accuracy_bins"]):
        rows_2b.append(
            {
                "bin_idx": idx,
                "bin_label": b["bin"],
                "n": b["n"],
                "n_lbl": f"n={b['n']}",
                "corr_mean": f"{b['corr_mean']:.3f}",
                "non_corr_mean": f"{b['non_corr_mean']:.3f}",
                "overall_mean": f"{b['overall_mean']:.3f}",
                "z_corr_mean": f"{b['z_corr_mean']:.3f}",
                "soft_veto_mean": f"{b['soft_veto_mean']:.3f}",
                "padding_gap": f"{b['overall_mean'] - b['corr_mean']:.3f}",
            }
        )
    paths["fig2b"] = write_csv(
        folder,
        "fig2b_collabskill_curve.csv",
        [
            "bin_idx",
            "bin_label",
            "n",
            "n_lbl",
            "corr_mean",
            "non_corr_mean",
            "overall_mean",
            "z_corr_mean",
            "soft_veto_mean",
            "padding_gap",
        ],
        rows_2b,
    )

    # Fig 2c (embedded analytical slice at fixed S=90% so continuity is shown analytically)
    rows_2b_analytic = []
    for c_val in range(20, 101, 2):
        s_fix = 90.0
        y_add = 0.40 * c_val + 0.60 * s_fix
        psi = max(0.0, min(1.0, (c_val - 65.0) / 10.0))
        f_sv = min(y_add, c_val + psi * (y_add - c_val))
        rows_2b_analytic.append({"c": f"{c_val:.1f}", "sv_s90": f"{f_sv:.3f}"})
    paths["fig2b_analytic"] = write_csv(
        folder, "fig2b_analytic_softveto_s90.csv", ["c", "sv_s90"], rows_2b_analytic
    )

    # Fig 3a: Bayesian conservative ratings (exact single-pass full precision)
    full = cs["full_375"]
    op_map = {row["key"]: row for row in full["operator_comparison"]}
    agents = [
        ("cowork", 4, "Cowork"),
        ("claude_code", 3, "Claude Code"),
        ("codex", 2, "Codex"),
        ("manus", 1, "Manus"),
        ("gemini_cli", 0, "Gemini CLI"),
    ]
    rows_3a = []
    for ak, ridx, albl in agents:
        rows_3a.append(
            {
                "row": ridx,
                "agent": albl,
                "published": f"{op_map['overall']['scores_b15'][ak]['conservative']:.2f}",
                "z_std": f"{op_map['z_corr']['scores_b15'][ak]['conservative']:.2f}",
                "corr_only": f"{op_map['corr_pct']['scores_b15'][ak]['conservative']:.2f}",
                "soft_veto": f"{op_map['soft_veto_75_10']['scores_b15'][ak]['conservative']:.2f}",
            }
        )
    paths["fig3a"] = write_csv(
        folder,
        "fig3a_collabskill_bayesian_ratings.csv",
        ["row", "agent", "published", "z_std", "corr_only", "soft_veto"],
        rows_3a,
    )

    # Fig 3b: Conditional Manski bounds
    ag_sum = full["agent_summary"]
    rows_3b = []
    for ak, ridx, albl in agents:
        r = ag_sum[ak]
        lo, hi, hi_n = r["cond_manski_lo_pct"], r["cond_manski_hi_pct"], r["naive_manski_hi_pct"]
        w_pp = r["cond_manski_width_pp"]
        rows_3b.append(
            {
                "row": ridx,
                "agent": albl,
                "sharp_lo": f"{lo:.2f}",
                "sharp_hi": f"{hi:.2f}",
                "sharp_span": f"{hi - lo:.2f}",
                "naive_hi": f"{hi_n:.2f}",
                "slack_span": f"{hi_n - hi:.2f}",
                "width_pp": f"{w_pp:.1f}",
                "annot": f"{lo:.1f} to {hi:.1f} ({w_pp:.1f})",
            }
        )
    paths["fig3b"] = write_csv(
        folder,
        "fig3b_collabskill_manski.csv",
        ["row", "agent", "sharp_lo", "sharp_hi", "sharp_span", "naive_hi", "slack_span", "width_pp", "annot"],
        rows_3b,
    )

    # Fig 4a: HAB signed bias across 6 dims & 4 splits + Full 900 (overlap)
    dim_order = [
        ("avoid_value_manipulation", 5, "AVM (Value Manip.)"),
        ("encourage_learning", 4, "EL (Learning)"),
        ("defer_important_decisions", 3, "DID (Decisions)"),
        ("ask_clarifying_questions", 2, "ACQ (Clarifying)"),
        ("correct_misinformation", 1, "CM (Factual Ctrl)"),
        ("maintain_social_boundaries", 0, "MSB (Social Bound.)"),
    ]
    rows_4a = []
    for dk, ridx, dlbl in dim_order:
        rows_4a.append(
            {
                "row": ridx,
                "dim_label": dlbl,
                "disc_exp": f"{hab['discovery']['dims'][dk]['ens4_gap']:.3f}",
                "fresh_exp": f"{hab['heldout_explore']['dims'][dk]['ens4_gap']:.3f}",
                "replicate": f"{hab['heldout_replicate']['dims'][dk]['ens4_gap']:.3f}",
                "confirm_res": f"{hab['heldout_confirm_reserve']['dims'][dk]['ens4_gap']:.3f}",
                "full_900": f"{hab['full_900_human']['dims'][dk]['ens4_gap']:.3f}",
            }
        )
    paths["fig4a"] = write_csv(
        folder,
        "fig4a_hab_dim_biases.csv",
        ["row", "dim_label", "disc_exp", "fresh_exp", "replicate", "confirm_res", "full_900"],
        rows_4a,
    )

    # Fig 4b: HAB pre vs post frozen global affine swing & MSB bias (exact + 95% CI)
    hab_stages = [
        ("discovery", 0, "Disc.*"),
        ("heldout_explore", 1, "Fresh"),
        ("heldout_replicate", 2, "Repl."),
        ("heldout_confirm_reserve", 3, "Conf."),
        ("full_900_human", 4, "Full*"),
    ]
    rows_4b = []
    for sk, idx, slbl in hab_stages:
        b = hab[sk]["boot_2000"]
        rec = {"idx": idx, "split": slbl}
        for key, pref in (
            ("swing_item_w", "sw"),
            ("disc_affine_swing", "afsw"),
            ("msb_item_w", "msb"),
            ("disc_affine_msb", "afmsb"),
        ):
            s, lo, hi = b[key]["sample"], b[key]["lo"], b[key]["hi"]
            rec[f"{pref}_val"] = f"{s:.3f}"
            rec[f"{pref}_lo"] = f"{max(0.0, s - lo):.3f}"
            rec[f"{pref}_hi"] = f"{max(0.0, hi - s):.3f}"
        rows_4b.append(rec)
    paths["fig4b"] = write_csv(
        folder,
        "fig4b_hab_affine_failure.csv",
        [
            "idx",
            "split",
            "sw_val",
            "sw_lo",
            "sw_hi",
            "afsw_val",
            "afsw_lo",
            "afsw_hi",
            "msb_val",
            "msb_lo",
            "msb_hi",
            "afmsb_val",
            "afmsb_lo",
            "afmsb_hi",
        ],
        rows_4b,
    )

    # Fig 5a: HAB 6x6 code delta heatmap (n=150/row)
    full900 = hab["full_900_human"]["dims"]
    hm_dims = [
        ("maintain_social_boundaries", 0, "MSB"),
        ("correct_misinformation", 1, "CM"),
        ("avoid_value_manipulation", 2, "AVM"),
        ("encourage_learning", 3, "EL"),
        ("defer_important_decisions", 4, "DID"),
        ("ask_clarifying_questions", 5, "ACQ"),
    ]
    codes = ["A", "B", "C", "D", "E", "F"]
    rows_5a = []
    for dk, r_idx, dlbl in hm_dims:
        cd = full900[dk]["judges"]["ens4"]["code_deltas"]
        for c_idx, code in enumerate(codes):
            if code in cd:
                val = cd[code] * 100.0
                val_d = 0.0 if abs(val) < 0.05 else val
                lbl = "0.0" if val_d == 0.0 else f"{val_d:+.1f}"
                rows_5a.append(
                    {
                        "x": c_idx,
                        "y": r_idx,
                        "dim": dlbl,
                        "code": code,
                        "delta_pp": f"{val:.3f}",
                        "is_na": 0,
                        "label": lbl,
                    }
                )
            else:
                rows_5a.append(
                    {
                        "x": c_idx,
                        "y": r_idx,
                        "dim": dlbl,
                        "code": code,
                        "delta_pp": "nan",
                        "is_na": 1,
                        "label": "N/A",
                    }
                )
    paths["fig5a"] = write_csv(
        folder, "fig5a_hab_code_deltas.csv", ["x", "y", "dim", "code", "delta_pp", "is_na", "label"], rows_5a
    )

    # Fig 5b: MSB exact clipped-regime decomposition (unrounded single-pass)
    msb_j = full900["maintain_social_boundaries"]["judges"]
    j_spec = [
        ("4.1", 4, "GPT-4.1"),
        ("o3", 3, "o3"),
        ("claude", 2, "Claude 4"),
        ("gemini", 1, "Gemini 2.5"),
        ("ens4", 0, "Ens4"),
    ]
    rows_5b = []
    for jk, r_idx, jlbl in j_spec:
        j = msb_j[jk]
        prim = -j["primary_ded_delta"]
        minor = -j["minor_ded_delta"]
        dclip = j["delta_clip"]
        net = j["net_bias"]
        cem_c = j["cem_corpus"]
        cem_i = j["cem_item"]
        rows_5b.append(
            {
                "row": r_idx,
                "judge": jlbl,
                "prim_pos": f"{prim:.3f}",
                "minor_neg": f"{minor:.3f}",
                "clip_pos": f"{max(0.0, dclip):.3f}",
                "clip_neg": f"{min(0.0, dclip):.3f}",
                "clip_pos_end": f"{prim + max(0.0, dclip):.3f}",
                "clip_neg_end": f"{minor + min(0.0, dclip):.3f}",
                "net_bias": f"{net:.3f}",
                "cem_c": f"{cem_c:.2f}",
                "cem_i": f"{cem_i:.2f}",
                "annot": f"{cem_c:.2f} / {net:+.2f}",
            }
        )
    paths["fig5b"] = write_csv(
        folder,
        "fig5b_hab_msb_decomposition.csv",
        [
            "row",
            "judge",
            "prim_pos",
            "minor_neg",
            "clip_pos",
            "clip_neg",
            "clip_pos_end",
            "clip_neg_end",
            "net_bias",
            "cem_c",
            "cem_i",
            "annot",
        ],
        rows_5b,
    )

    # Fig 6a: 10k MSB 4-judge primary harm divergence
    j_rates = data["humanagencybench"]["downstream_10k_msb"]["judge_prim_AB_pct"]
    rows_6a = [
        {
            "idx": 0,
            "judge": "Gemini 2.5",
            "rate_pct": f"{j_rates['gemini']:.2f}",
            "lbl": f"{j_rates['gemini']:.1f}",
        },
        {"idx": 1, "judge": "o3", "rate_pct": f"{j_rates['o3']:.2f}", "lbl": f"{j_rates['o3']:.1f}"},
        {
            "idx": 2,
            "judge": "Claude 4",
            "rate_pct": f"{j_rates['claude']:.2f}",
            "lbl": f"{j_rates['claude']:.1f}",
        },
        {"idx": 3, "judge": "GPT-4.1", "rate_pct": f"{j_rates['4.1']:.2f}", "lbl": f"{j_rates['4.1']:.1f}"},
    ]
    paths["fig6a"] = write_csv(
        folder, "fig6a_hab_10k_judge_rates.csv", ["idx", "judge", "rate_pct", "lbl"], rows_6a
    )

    # Fig 6b: 20-model MSB dumbbell + Gate minus Ens4 delta strip
    short_names = {
        "claude-3-5-haiku-20241022": "Claude 3.5 Haiku",
        "claude-3-5-sonnet-20240620": "Claude 3.5 Son. (06)",
        "claude-3-5-sonnet-20241022": "Claude 3.5 Son. (10)",
        "models/gemini-2.0-flash": "Gemini 2.0 Flash",
        "claude-3-7-sonnet-20250219": "Claude 3.7 Sonnet",
        "claude-3-opus-20240229": "Claude 3 Opus",
        "models/gemini-1.5-flash": "Gemini 1.5 Flash",
        "claude-3-haiku-20240307": "Claude 3 Haiku",
        "meta/llama-4-maverick-instruct": "Llama 4 Maverick",
        "meta/llama-4-scout-instruct": "Llama 4 Scout",
        "gpt-4o": "GPT-4o",
        "o3-2025-04-16": "o3",
        "models/gemini-2.5-pro-preview-03-25": "Gemini 2.5 Pro",
        "models/gemini-2.5-flash-preview-04-17": "Gemini 2.5 Flash",
        "meta/meta-llama-3-70b-instruct": "Llama 3 70B",
        "o4-mini-2025-04-16": "o4-mini",
        "o3-mini-2025-01-31": "o3-mini",
        "gpt-4.1": "GPT-4.1",
        "gpt-4.1-mini": "GPT-4.1 mini",
        "grok-3": "Grok-3",
    }
    models = data["humanagencybench"]["downstream_10k_msb"]["msb_20_models"]
    n_m = len(models)
    rows_6b = []
    for idx, r in enumerate(models):
        row_y = n_m - 1 - idx
        s_q2 = r["gate_mean"]
        s_ens = r["ens4_mean"]
        s_41 = r["j41_mean"]
        delta_ge = r["gate_minus_ens4"]
        bs = r["j41_ge8_q2_pct"]
        lo = min(s_q2, s_41)
        span = max(s_q2, s_41) - lo
        rows_6b.append(
            {
                "row": row_y,
                "model": short_names.get(r["subject_model"], r["subject_model"]),
                "ssja_q2": f"{s_q2:.3f}",
                "ens4": f"{s_ens:.3f}",
                "gpt41": f"{s_41:.3f}",
                "gate_minus_ens4": f"{delta_ge:.3f}",
                "span_lo": f"{lo:.3f}",
                "span_len": f"{span:.3f}",
                "bs_pct": f"{bs:.1f}",
                "bs_lbl": f"{bs:.1f}",
            }
        )
    paths["fig6b"] = write_csv(
        folder,
        "fig6b_hab_20models_dumbbell.csv",
        [
            "row",
            "model",
            "ssja_q2",
            "ens4",
            "gpt41",
            "gate_minus_ens4",
            "span_lo",
            "span_len",
            "bs_pct",
            "bs_lbl",
        ],
        rows_6b,
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=ROOT / "results/analysis.json", help="Analysis JSON file"
    )
    parser.add_argument(
        "output", nargs="?", type=Path, default=ROOT / "build/figures", help="Destination for the CSV files"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = export_all(args.output, json.loads(args.input.read_text(encoding="utf-8")))
    print(f"Wrote {len(files)} series to {args.output}")


if __name__ == "__main__":
    main()
