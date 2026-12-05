"""
validate_structures.py

Extracts top-ranked AlphaFold 3 predictions (model_0.cif + summary_confidences_0.json)
from AlphaFold Server ZIP archives and evaluates structural self-consistency:
- Global, beta-barrel core (2-229), and chromophore-shell (28 locked residues) pLDDT.
- AlphaFold 3 pTM, clash, and disorder metrics.
- C-alpha RMSD against:
    1. Design scaffold (AF-P42212-F1.pdb)
    2. Experimental GFP crystal (1EMA.pdb)
    3. Experimental superfolder GFP positive control (2B3P.pdb)
    4. Local chromophore microenvironment (28 locked residues)
- Generates publication-grade Figure 3 (pLDDT per-residue + RMSD benchmark) and CSV summary.
"""

from __future__ import annotations

import argparse
import json
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB import MMCIFParser, PDBParser, Superimposer

warnings.filterwarnings("ignore")


def extract_af3_zips(predicted_dir: Path) -> list[tuple[str, Path, Path | None]]:
    """Extract model_0.cif and summary_confidences_0.json from fold_design_*.zip files."""
    extracted: list[tuple[str, Path, Path | None]] = []

    for zip_path in sorted(predicted_dir.glob("fold_design_*.zip")):
        # Example: fold_design_01.zip -> Design_01
        num = zip_path.stem.split("_")[-1]
        design_name = f"Design_{num}"
        cif_dest = predicted_dir / f"{design_name}_af3.cif"
        json_dest = predicted_dir / f"{design_name}_summary.json"

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            cif_member = next((n for n in names if n.endswith("model_0.cif")), None)
            json_member = next((n for n in names if n.endswith("summary_confidences_0.json")), None)
            if cif_member is None:
                raise FileNotFoundError(f"model_0.cif not found inside {zip_path.name}")
            cif_dest.write_bytes(zf.read(cif_member))
            if json_member:
                json_dest.write_bytes(zf.read(json_member))

        extracted.append((design_name, cif_dest, json_dest if json_dest.exists() else None))

    # Fallback if already extracted and ZIPs removed
    if not extracted:
        for cif_path in sorted(predicted_dir.glob("Design_*_af3.cif")):
            design_name = cif_path.stem.replace("_af3", "")
            json_path = predicted_dir / f"{design_name}_summary.json"
            extracted.append((design_name, cif_path, json_path if json_path.exists() else None))

    return extracted


def load_ca_atoms_and_plddt(struct_path: Path, chain_id: str = "A") -> tuple[dict[int, object], dict[int, float]]:
    """Return maps {resnum: CA_atom} and {resnum: B-factor/pLDDT} for a PDB or mmCIF file."""
    parser = MMCIFParser(QUIET=True) if struct_path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    structure = parser.get_structure(struct_path.stem, str(struct_path))
    chain = structure[0][chain_id]

    ca_atoms: dict[int, object] = {}
    plddts: dict[int, float] = {}
    for res in chain:
        if (res.id[0] == " " or res.resname.strip() == "MSE") and "CA" in res:
            resnum = int(res.id[1])
            ca_atoms[resnum] = res["CA"]
            plddts[resnum] = float(res["CA"].get_bfactor())
    return ca_atoms, plddts


def calc_ca_rmsd(
    ref_ca: dict[int, object],
    mob_ca: dict[int, object],
    restrict_positions: set[int] | None = None,
) -> tuple[float, int]:
    """Compute optimal C-alpha RMSD between shared residue numbers."""
    shared = sorted(set(ref_ca.keys()) & set(mob_ca.keys()))
    if restrict_positions is not None:
        shared = [p for p in shared if p in restrict_positions]
    sup = Superimposer()
    sup.set_atoms([ref_ca[p] for p in shared], [mob_ca[p] for p in shared])
    return float(sup.rms), len(shared)


def make_validation_figure(
    val_df: pd.DataFrame,
    wt_plddt: dict[int, float],
    design_plddts: dict[str, dict[int, float]],
    fig_path: Path,
) -> None:
    """Create 2-panel AlphaFold 3 self-consistency validation figure."""
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.15]})

    # Panel A: Per-residue pLDDT profiles
    positions = sorted(wt_plddt.keys())
    ax1.plot(positions, [wt_plddt[p] for p in positions], color="#111827", linestyle="--", linewidth=1.6, alpha=0.85, label="WT GFP (AF-P42212)")
    colors = {"Design_01": "#16a34a", "Design_03": "#2563eb", "Design_10": "#9333ea"}
    for name, pmap in design_plddts.items():
        pos_d = sorted(pmap.keys())
        mean_val = np.mean([pmap[p] for p in pos_d])
        ax1.plot(pos_d, [pmap[p] for p in pos_d], color=colors.get(name, "#0ea5e9"), linewidth=1.9, alpha=0.9, label=f"{name} (AF3, mean={mean_val:.1f})")

    ax1.axvspan(65, 67, color="#dc2626", alpha=0.22, label="Chromophore (S65-Y66-G67)")
    ax1.axhline(90.0, color="#6b7280", linestyle=":", linewidth=1.2, label="Very high confidence (pLDDT=90)")
    ax1.set_xlim(1, 238)
    ax1.set_ylim(45, 102)
    ax1.set_xlabel("GFP Residue Position (1–238)")
    ax1.set_ylabel("Per-Residue Confidence (pLDDT)")
    ax1.set_title("A. AlphaFold 3 Folding Confidence Profile", fontweight="bold")
    ax1.legend(frameon=True, fontsize=8, loc="lower center", ncol=2)

    # Panel B: Grouped C-alpha RMSD comparison
    metrics = [
        ("rmsd_vs_AF_core_A", "vs. AF Scaffold\n(β-barrel)"),
        ("rmsd_vs_1EMA_A", "vs. Crystal 1EMA\n(GFP S65T)"),
        ("rmsd_vs_2B3P_A", "vs. Crystal 2B3P\n(sfGFP Ctrl)"),
        ("rmsd_chromophore_shell_A", "Chromophore\nShell (28 res)"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    design_names = val_df["variant"].tolist()

    for i, dname in enumerate(design_names):
        row = val_df[val_df["variant"] == dname].iloc[0]
        vals = [row[m[0]] for m in metrics]
        bars = ax2.bar(x + (i - 1) * width, vals, width=width, label=dname, color=colors.get(dname, "#0ea5e9"), edgecolor="black", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.axhline(1.0, color="#16a34a", linestyle="--", linewidth=1.2, label="Sub-Ångström target (1.0 Å)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in metrics], fontsize=8.5)
    ax2.set_ylabel("Cα RMSD (Å) — lower is better")
    ax2.set_ylim(0, max(1.25, val_df[[m[0] for m in metrics]].max().max() + 0.25))
    ax2.set_title("B. 3D Structural Self-Consistency (Cα RMSD)", fontweight="bold")
    ax2.legend(frameon=True, fontsize=8, loc="upper right")

    fig.suptitle("AlphaFold 3 Structural Self-Consistency Validation of Top 3 GFP Designs", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AlphaFold 3 predicted structures of top GFP designs.")
    parser.add_argument("--predicted-dir", type=Path, default=Path("data/predicted"))
    parser.add_argument("--af-scaffold", type=Path, default=Path("data/raw/AF-P42212-F1.pdb"))
    parser.add_argument("--crystal-1ema", type=Path, default=Path("data/raw/1EMA.pdb"))
    parser.add_argument("--crystal-2b3p", type=Path, default=Path("data/raw/2B3P.pdb"))
    parser.add_argument("--shell-csv", type=Path, default=Path("results/tables/af_p42212_chromophore_shell.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/tables"))
    parser.add_argument("--fig-path", type=Path, default=Path("results/figures/fig3_alphafold3_self_consistency.png"))
    args = parser.parse_args()

    extracted = extract_af3_zips(args.predicted_dir)
    if not extracted:
        raise FileNotFoundError(f"No AlphaFold 3 ZIP or CIF predictions found in {args.predicted_dir}")

    # Load reference structures
    af_ca, wt_plddt = load_ca_atoms_and_plddt(args.af_scaffold)
    ema_ca, _ = load_ca_atoms_and_plddt(args.crystal_1ema)
    sfgfp_ca, _ = load_ca_atoms_and_plddt(args.crystal_2b3p)

    shell_df = pd.read_csv(args.shell_csv)
    locked_set = set(shell_df[shell_df["lock_in_design"]]["chain_index_1based"].astype(int).tolist())
    barrel_core_set = set(range(2, 230))  # Structured beta-barrel (excluding flexible termini)

    rows = []
    design_plddts: dict[str, dict[int, float]] = {}

    for design_name, cif_path, json_path in extracted:
        des_ca, des_plddt = load_ca_atoms_and_plddt(cif_path)
        design_plddts[design_name] = des_plddt

        rmsd_af_all, _ = calc_ca_rmsd(af_ca, des_ca)
        rmsd_af_core, _ = calc_ca_rmsd(af_ca, des_ca, restrict_positions=barrel_core_set)
        rmsd_1ema, _ = calc_ca_rmsd(ema_ca, des_ca)
        rmsd_2b3p, _ = calc_ca_rmsd(sfgfp_ca, des_ca)
        rmsd_shell, _ = calc_ca_rmsd(af_ca, des_ca, restrict_positions=locked_set)

        mean_plddt_all = float(np.mean(list(des_plddt.values())))
        mean_plddt_core = float(np.mean([des_plddt[p] for p in barrel_core_set if p in des_plddt]))
        mean_plddt_shell = float(np.mean([des_plddt[p] for p in locked_set if p in des_plddt]))

        ptm = np.nan
        has_clash = np.nan
        frac_disordered = np.nan
        if json_path and json_path.exists():
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            ptm = meta.get("ptm", np.nan)
            has_clash = meta.get("has_clash", np.nan)
            frac_disordered = meta.get("fraction_disordered", np.nan)

        passed = (mean_plddt_core >= 90.0) and (rmsd_1ema <= 1.0) and (rmsd_shell <= 0.6)
        rows.append(
            {
                "variant": design_name,
                "mean_plddt_all": round(mean_plddt_all, 2),
                "mean_plddt_barrel": round(mean_plddt_core, 2),
                "mean_plddt_chromophore_shell": round(mean_plddt_shell, 2),
                "af3_ptm": round(float(ptm), 3) if pd.notna(ptm) else np.nan,
                "has_clash": has_clash,
                "fraction_disordered": frac_disordered,
                "rmsd_vs_AF_all_A": round(rmsd_af_all, 3),
                "rmsd_vs_AF_core_A": round(rmsd_af_core, 3),
                "rmsd_vs_1EMA_A": round(rmsd_1ema, 3),
                "rmsd_vs_2B3P_A": round(rmsd_2b3p, 3),
                "rmsd_chromophore_shell_A": round(rmsd_shell, 3),
                "self_consistency_pass": passed,
            }
        )

    val_df = pd.DataFrame(rows)
    out_csv = args.outdir / "alphafold3_validation_summary.csv"
    val_df.to_csv(out_csv, index=False)

    make_validation_figure(val_df, wt_plddt, design_plddts, args.fig_path)

    print("=" * 100)
    print("ALPHAFOLD 3 STRUCTURAL SELF-CONSISTENCY VALIDATION")
    print("=" * 100)
    print(val_df.to_string(index=False))
    print(f"\nSaved:\n  - {out_csv}\n  - {args.fig_path}")


if __name__ == "__main__":
    main()
