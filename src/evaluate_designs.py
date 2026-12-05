"""
evaluate_designs.py

Quantitative biophysical & structural evaluation of ProteinMPNN GFP designs
against Wild-Type GFP (UniProt: P42212 / AF-P42212-F1.pdb) and the experimental
positive control Superfolder GFP (sfGFP, PDB: 2B3P, Pedelacq et al., 2006).

Key analyses:
1. QC check: verifies 100% conservation of all 28 locked chromophore-shell positions.
2. Solvent accessibility (Shrake-Rupley SASA/RSA) on AF-P42212-F1.pdb to separate
   buried core (RSA < 20%) vs. solvent-exposed surface (RSA >= 20%).
3. Biophysical profiling (ProtParam): GRAVY hydropathy, instability index, pI,
   net charge at pH 7.4, surface hydrophobic fraction, and surface charged fraction.
4. Multi-criteria ranking to select top 3 diverse candidates for AlphaFold validation.
5. Exports clean English CSV tables, top-3 FASTA, and publication-grade PNG figures.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import SeqIO
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.SeqUtils.ProtParam import ProteinAnalysis

warnings.filterwarnings("ignore")

# Max ASA values (Angstrom^2) from Tien et al. (2013), PLoS ONE 8(11): e80635
MAX_ASA_TIEN = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

HYDROPHOBIC_AA = set("AVILMFWY")
CHARGED_AA = set("DEKR")

# Canonical full-length sfGFP mutations relative to WT GFP P42212 (Pedelacq et al., 2006 / 2B3P):
# Includes EGFP (F64L, S65T), cycle-3 (F99S, M153T, V163A), folding-reporter/superfolder
# (S30R, Y39N, N105T, Y145F, I171V, A206V) and Q80R (common GFP cloning background in 1EMA/2B3P).
SFGFP_MUTATIONS = {
    30: "R", 39: "N", 64: "L", 65: "T", 80: "R",
    99: "S", 105: "T", 145: "F", 153: "T", 163: "A",
    171: "V", 206: "V",
}


def compute_residue_rsa(pdb_path: Path, chain_id: str = "A") -> pd.DataFrame:
    """Compute per-residue SASA and Relative Solvent Accessibility (RSA) via Shrake-Rupley."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("AF", str(pdb_path))
    sr = ShrakeRupley()
    sr.compute(structure, level="R")

    rows = []
    chain = structure[0][chain_id]
    for idx, res in enumerate([r for r in chain if r.id[0] == " "], start=1):
        aa = protein_letters_3to1.get(res.resname.strip(), "X")
        sasa = float(res.sasa)
        max_asa = MAX_ASA_TIEN.get(aa, 200.0)
        rsa = min(sasa / max_asa, 1.0)
        rows.append(
            {
                "pos": idx,
                "wt_aa": aa,
                "sasa_A2": round(sasa, 2),
                "rsa": round(rsa, 3),
                "region": "Surface" if rsa >= 0.20 else "Core",
            }
        )
    return pd.DataFrame(rows)


def build_sfgfp_sequence(wt_seq: str) -> str:
    """Build full-length 238 aa sfGFP reference sequence from WT GFP (P42212)."""
    seq_list = list(wt_seq)
    for pos_1based, new_aa in SFGFP_MUTATIONS.items():
        seq_list[pos_1based - 1] = new_aa
    return "".join(seq_list)


def profile_sequence(
    name: str,
    category: str,
    seq: str,
    wt_seq: str,
    surface_idx: list[int],
    core_idx: list[int],
    locked_positions: set[int],
    mpnn_score: float | None = None,
) -> dict:
    """Compute biophysical, structural-surface, and QC metrics for a single GFP variant."""
    pa = ProteinAnalysis(seq)
    n = len(seq)
    identity = sum(a == b for a, b in zip(seq, wt_seq)) / n

    locked_conserved = sum(seq[p - 1] == wt_seq[p - 1] for p in locked_positions)
    surface_aas = [seq[i] for i in surface_idx]
    core_aas = [seq[i] for i in core_idx]

    surf_hydro = sum(aa in HYDROPHOBIC_AA for aa in surface_aas) / len(surface_aas) * 100.0
    surf_charged = sum(aa in CHARGED_AA for aa in surface_aas) / len(surface_aas) * 100.0
    surf_mut_rate = sum(seq[i] != wt_seq[i] for i in surface_idx) / len(surface_idx) * 100.0
    core_mut_rate = sum(seq[i] != wt_seq[i] for i in core_idx) / len(core_idx) * 100.0

    return {
        "variant": name,
        "category": category,
        "length": n,
        "mpnn_score": round(mpnn_score, 4) if mpnn_score is not None else np.nan,
        "seq_identity_pct": round(identity * 100.0, 1),
        "locked_conserved": f"{locked_conserved}/{len(locked_positions)}",
        "locked_ok": locked_conserved == len(locked_positions),
        "met1_preserved": seq[0] == "M",
        "n_cysteines": seq.count("C"),
        "gravy": round(pa.gravy(), 3),
        "instability_index": round(pa.instability_index(), 2),
        "isoelectric_point": round(pa.isoelectric_point(), 2),
        "net_charge_pH7_4": round(pa.charge_at_pH(7.4), 2),
        "surface_hydrophobic_pct": round(surf_hydro, 1),
        "surface_charged_pct": round(surf_charged, 1),
        "surface_mut_rate_pct": round(surf_mut_rate, 1),
        "core_mut_rate_pct": round(core_mut_rate, 1),
        "sequence": seq,
    }


def make_figures(eval_df: pd.DataFrame, rsa_df: pd.DataFrame, designs_seqs: list[str], locked_set: set[int], fig_dir: Path) -> None:
    """Generate two publication-quality figures comparing WT, sfGFP, and ProteinMPNN designs."""
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
    fig_dir.mkdir(parents=True, exist_ok=True)

    wt_row = eval_df[eval_df["category"] == "WT_Control"].iloc[0]
    sf_row = eval_df[eval_df["category"] == "sfGFP_Positive_Control"].iloc[0]
    des_df = eval_df[eval_df["category"].isin(["ProteinMPNN", "Top3_Candidate"])].copy()
    top_df = eval_df[eval_df["category"] == "Top3_Candidate"].copy()

    # --- Figure 1: 2x2 Biophysical & Design Benchmark ---
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0), dpi=300)

    # Panel A: MPNN Score vs Sequence Identity
    ax = axes[0, 0]
    other = des_df[des_df["category"] == "ProteinMPNN"]
    ax.scatter(other["seq_identity_pct"], other["mpnn_score"], s=75, color="#64748b", alpha=0.85, label="ProteinMPNN designs")
    ax.scatter(top_df["seq_identity_pct"], top_df["mpnn_score"], s=130, color="#16a34a", edgecolor="black", linewidth=1.2, zorder=5, label="Top 3 selected")
    ax.axhline(wt_row["mpnn_score"], color="#dc2626", linestyle="--", linewidth=1.4, label=f"WT GFP score ({wt_row['mpnn_score']:.2f})")
    offsets_a = {"Design_01": (-58, 7), "Design_03": (6, 6), "Design_10": (6, -12)}
    for _, r in top_df.iterrows():
        ox, oy = offsets_a.get(r["variant"], (5, 5))
        ax.annotate(r["variant"], (r["seq_identity_pct"], r["mpnn_score"]), xytext=(ox, oy), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlim(65.5, 76.8)
    ax.set_xlabel("Sequence Identity vs. WT GFP (%)")
    ax.set_ylabel("ProteinMPNN Score\n(lower = better)")
    ax.set_title("A. Sequence Recovery vs. ProteinMPNN Score", fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="center right")

    # Panel B: Global GRAVY Hydropathy (more negative = more hydrophilic)
    ax = axes[0, 1]
    order_cats = ["WT_Control", "sfGFP_Positive_Control", "ProteinMPNN", "Top3_Candidate"]
    labels_cats = ["WT GFP\n(P42212)", "sfGFP\n(2B3P Ctrl)", "MPNN\n(Other 13)", "Top 3\nCandidates"]
    palette = ["#dc2626", "#2563eb", "#94a3b8", "#16a34a"]
    plot_b = eval_df.copy()
    sns.stripplot(data=plot_b, x="category", y="gravy", order=order_cats, palette=palette, size=9, edgecolor="black", linewidth=0.8, ax=ax)
    ax.axhline(wt_row["gravy"], color="#dc2626", linestyle=":", alpha=0.7)
    ax.axhline(sf_row["gravy"], color="#2563eb", linestyle=":", alpha=0.7)
    ax.set_xticklabels(labels_cats)
    ax.set_xlabel("")
    ax.set_ylabel("GRAVY Hydropathy\n(lower = more hydrophilic)")
    ax.set_title("B. Global Hydrophilicity (Kyte-Doolittle GRAVY)", fontweight="bold")

    # Panel C: Surface Hydrophobicity vs. Surface Charged Fraction (solubility proxy)
    ax = axes[1, 0]
    ax.scatter(other["surface_hydrophobic_pct"], other["surface_charged_pct"], s=80, color="#64748b", alpha=0.85, label="ProteinMPNN designs")
    ax.scatter(top_df["surface_hydrophobic_pct"], top_df["surface_charged_pct"], s=140, color="#16a34a", edgecolor="black", linewidth=1.2, zorder=5, label="Top 3 selected")
    ax.scatter([wt_row["surface_hydrophobic_pct"]], [wt_row["surface_charged_pct"]], s=150, marker="D", color="#dc2626", edgecolor="black", zorder=6, label="WT GFP (P42212)")
    ax.scatter([sf_row["surface_hydrophobic_pct"]], [sf_row["surface_charged_pct"]], s=150, marker="s", color="#2563eb", edgecolor="black", zorder=6, label="sfGFP (2B3P Ctrl)")
    offsets_c = {"Design_03": (7, 2), "Design_01": (7, -10), "Design_10": (7, -3)}
    for _, r in top_df.iterrows():
        ox, oy = offsets_c.get(r["variant"], (5, 4))
        ax.annotate(r["variant"], (r["surface_hydrophobic_pct"], r["surface_charged_pct"]), xytext=(ox, oy), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Exposed Surface Hydrophobic Residues (%)\n(lower = less aggregation-prone)")
    ax.set_ylabel("Exposed Surface Charged\nResidues (%) (higher = better)")
    ax.set_title("C. Solvent-Exposed Surface Solubility Profile", fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="lower left")

    # Panel D: Instability Index (< 40 indicates stable protein)
    ax = axes[1, 1]
    sns.stripplot(data=plot_b, x="category", y="instability_index", order=order_cats, palette=palette, size=9, edgecolor="black", linewidth=0.8, ax=ax)
    ax.axhline(40.0, color="#111827", linestyle="--", linewidth=1.2, label="Stability threshold (40)")
    ax.set_xticklabels(labels_cats)
    ax.set_xlabel("")
    ax.set_ylabel("ProtParam Instability Index\n(< 40 = stable)")
    ax.set_title("D. Predicted Protein Stability (Guruprasad Index)", fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="lower left")

    fig.suptitle("GFP AI-Assisted Redesign: Biophysical Benchmark vs. WT & sfGFP Controls", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(fig_dir / "fig1_biophysical_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Core vs. Surface Mutation Profile across Sequence ---
    wt_seq = wt_row["sequence"]
    pos_mut_freq = []
    for i in range(len(wt_seq)):
        mut_pct = sum(s[i] != wt_seq[i] for s in designs_seqs) / len(designs_seqs) * 100.0
        pos_mut_freq.append(mut_pct)

    rsa_df = rsa_df.copy()
    rsa_df["mut_freq_pct"] = pos_mut_freq
    rsa_df["locked"] = rsa_df["pos"].isin(locked_set)
    rsa_df["zone"] = np.where(
        rsa_df["locked"],
        "Locked Chromophore Shell (<=5 A)",
        np.where(rsa_df["region"] == "Core", "Buried Core (RSA < 20%)", "Exposed Surface (RSA >= 20%)"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [2.2, 1.1]})

    color_map = {
        "Locked Chromophore Shell (<=5 A)": "#f59e0b",
        "Buried Core (RSA < 20%)": "#3b82f6",
        "Exposed Surface (RSA >= 20%)": "#10b981",
    }
    for zone_name, col in color_map.items():
        sub = rsa_df[rsa_df["zone"] == zone_name]
        ax1.bar(sub["pos"], sub["mut_freq_pct"], color=col, width=1.0, label=zone_name, alpha=0.9)
    ax1.axvspan(64.5, 67.5, color="#dc2626", alpha=0.25, label="Chromophore (S65-Y66-G67)")
    ax1.set_xlabel("GFP Residue Position (1–238)")
    ax1.set_ylabel("Mutation Frequency Across 16 Designs (%)")
    ax1.set_title("A. Per-Residue Mutation Map (ProteinMPNN, T=0.2)", fontweight="bold", pad=28)
    ax1.set_xlim(0, 240)
    ax1.set_ylim(0, 108)
    ax1.legend(frameon=True, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)

    zone_order = ["Locked Chromophore Shell (<=5 A)", "Buried Core (RSA < 20%)", "Exposed Surface (RSA >= 20%)"]
    zone_means = [rsa_df[rsa_df["zone"] == z]["mut_freq_pct"].mean() for z in zone_order]
    bars = ax2.bar(["Locked\nShell", "Buried\nCore", "Exposed\nSurface"], zone_means, color=[color_map[z] for z in zone_order], edgecolor="black", linewidth=0.9)
    for bar, val in zip(bars, zone_means):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax2.set_ylabel("Mean Mutation Rate (%)")
    ax2.set_ylim(0, max(zone_means) + 12)
    ax2.set_title("B. Redesign Focus: Core vs. Surface", fontweight="bold")

    fig.suptitle("ProteinMPNN Preserves the Buried Core & Chromophore While Redesigning the Exposed Surface", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_core_vs_surface_redesign.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ProteinMPNN GFP designs vs. WT and sfGFP.")
    parser.add_argument("--af-pdb", type=Path, default=Path("data/raw/AF-P42212-F1.pdb"))
    parser.add_argument("--designs-fasta", type=Path, default=Path("data/designs/gfp_proteinmpnn_designs.fasta"))
    parser.add_argument("--designs-csv", type=Path, default=Path("data/designs/gfp_proteinmpnn_designs.csv"))
    parser.add_argument("--shell-csv", type=Path, default=Path("results/tables/af_p42212_chromophore_shell.csv"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    # 1. Compute SASA/RSA on AF-P42212-F1.pdb
    rsa_df = compute_residue_rsa(args.af_pdb)
    wt_seq = "".join(rsa_df["wt_aa"].tolist())
    surface_idx = [p - 1 for p in rsa_df[rsa_df["region"] == "Surface"]["pos"].tolist()]
    core_idx = [p - 1 for p in rsa_df[rsa_df["region"] == "Core"]["pos"].tolist()]

    # Load locked positions from prepare_af_scaffold output
    shell_df = pd.read_csv(args.shell_csv)
    locked_positions = set(shell_df[shell_df["lock_in_design"]]["chain_index_1based"].astype(int).tolist())

    # Parse WT ProteinMPNN score from FASTA header (first record)
    fasta_records = list(SeqIO.parse(str(args.designs_fasta), "fasta"))
    wt_header = fasta_records[0].description
    wt_mpnn_score = float(wt_header.split("score=")[1].split("|")[0])

    # Load ProteinMPNN design table
    raw_csv = pd.read_csv(args.designs_csv)

    # 2. Profile WT GFP, sfGFP positive control, and all 16 ProteinMPNN designs
    rows = []
    rows.append(
        profile_sequence(
            name="WT_GFP_P42212",
            category="WT_Control",
            seq=wt_seq,
            wt_seq=wt_seq,
            surface_idx=surface_idx,
            core_idx=core_idx,
            locked_positions=locked_positions,
            mpnn_score=wt_mpnn_score,
        )
    )
    sfgfp_seq = build_sfgfp_sequence(wt_seq)
    rows.append(
        profile_sequence(
            name="sfGFP_2B3P_Ctrl",
            category="sfGFP_Positive_Control",
            seq=sfgfp_seq,
            wt_seq=wt_seq,
            surface_idx=surface_idx,
            core_idx=core_idx,
            locked_positions=locked_positions,
            mpnn_score=None,
        )
    )

    design_seqs = []
    for _, r in raw_csv.iterrows():
        raw_name = str(r["diseño"]).replace("diseño_", "Design_")
        seq = str(r["secuencia"]).strip()
        score = float(r["score"])
        design_seqs.append(seq)
        rows.append(
            profile_sequence(
                name=raw_name,
                category="ProteinMPNN",
                seq=seq,
                wt_seq=wt_seq,
                surface_idx=surface_idx,
                core_idx=core_idx,
                locked_positions=locked_positions,
                mpnn_score=score,
            )
        )

    eval_df = pd.DataFrame(rows)

    # 3. Objective multi-criteria ranking for Top 3 candidates
    # Criteria: locked_ok == True, prefer Met1 preserved, low mpnn_score, low surface_hydrophobic_pct,
    # low GRAVY (more hydrophilic), and low instability_index.
    des_mask = eval_df["category"] == "ProteinMPNN"
    candidates = eval_df[des_mask & eval_df["locked_ok"]].copy()

    # Standardize (z-score) key metrics where lower is better
    for col in ["mpnn_score", "surface_hydrophobic_pct", "gravy", "instability_index"]:
        std = candidates[col].std()
        candidates[f"z_{col}"] = (candidates[col] - candidates[col].mean()) / (std if std > 0 else 1.0)

    # Composite score (lower = better); bonus (-0.75) for naturally preserving start Met1
    candidates["composite_rank_score"] = (
        0.35 * candidates["z_mpnn_score"]
        + 0.30 * candidates["z_surface_hydrophobic_pct"]
        + 0.20 * candidates["z_gravy"]
        + 0.15 * candidates["z_instability_index"]
        - 0.75 * candidates["met1_preserved"].astype(float)
    )
    candidates = candidates.sort_values("composite_rank_score")
    top3_names = candidates.head(3)["variant"].tolist()

    eval_df.loc[eval_df["variant"].isin(top3_names), "category"] = "Top3_Candidate"
    score_map = dict(zip(candidates["variant"], candidates["composite_rank_score"].round(3)))
    eval_df["composite_rank_score"] = eval_df["variant"].map(score_map)

    # 4. Save summary CSV and Top-3 FASTA (for AlphaFold Server)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.tables_dir / "design_evaluation_summary.csv"
    eval_df.to_csv(summary_csv, index=False)

    top3_fasta = args.tables_dir / "top3_candidates_for_alphafold.fasta"
    with open(top3_fasta, "w", encoding="utf-8") as f:
        for name in top3_names:
            row = eval_df[eval_df["variant"] == name].iloc[0]
            f.write(
                f">{row['variant']}|score={row['mpnn_score']}|id={row['seq_identity_pct']}%|"
                f"GRAVY={row['gravy']}|surf_hydro={row['surface_hydrophobic_pct']}%\n"
                f"{row['sequence']}\n"
            )

    # 5. Generate figures
    make_figures(eval_df, rsa_df, design_seqs, locked_positions, args.figures_dir)

    # 6. Print clean console report
    cols_show = [
        "variant", "category", "mpnn_score", "seq_identity_pct", "locked_conserved",
        "met1_preserved", "n_cysteines", "gravy", "surface_hydrophobic_pct",
        "surface_charged_pct", "instability_index", "net_charge_pH7_4",
    ]
    print("=" * 100)
    print("BIOPHYSICAL EVALUATION SUMMARY (WT GFP vs. sfGFP Control vs. 16 ProteinMPNN Designs)")
    print("=" * 100)
    print(eval_df[cols_show].to_string(index=False))

    print("\n" + "=" * 100)
    print(f"TOP 3 CANDIDATES SELECTED FOR 3D ALPHAFOLD SELF-CONSISTENCY VALIDATION: {top3_names}")
    print("=" * 100)
    print(f"Saved:\n  - {summary_csv}\n  - {top3_fasta}")
    print(f"  - {args.figures_dir / 'fig1_biophysical_benchmark.png'}")
    print(f"  - {args.figures_dir / 'fig2_core_vs_surface_redesign.png'}")


if __name__ == "__main__":
    main()
