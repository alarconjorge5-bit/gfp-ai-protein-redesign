"""
analyze_chromophore.py

Programmatic structural analysis of GFP (PDB: 1EMA) and superfolder GFP (PDB: 2B3P).
- Identifies the chromophore (CRO) microenvironment within a configurable distance cutoff.
- Handles crystallographic selenomethionines (MSE -> MET) cleanly.
- Compares 1EMA vs. 2B3P (experimental positive control) to list superfolder mutations
  and check whether they lie outside the locked chromophore shell.
- Exports reproducible tables and ProteinMPNN-ready fixed position strings.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser

warnings.filterwarnings("ignore")

THREE_TO_ONE = {**protein_letters_3to1, "MSE": "M", "CRO": "X"}


def is_protein_residue(residue) -> bool:
    """Return True for standard amino acids and selenomethionine (MSE)."""
    hetflag = residue.id[0]
    return hetflag == " " or residue.resname.strip() == "MSE"


def min_heavy_atom_distance(res_a, res_b) -> float:
    """Compute minimum Euclidean distance (Angstroms) between heavy atoms of two residues."""
    coords_a = np.array([a.coord for a in res_a.get_atoms() if a.element != "H"])
    coords_b = np.array([a.coord for a in res_b.get_atoms() if a.element != "H"])
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(dists.min())


def extract_chain_info(pdb_path: Path, chain_id: str = "A"):
    """Load PDB chain, returning chromophore residue and map {resnum: residue}."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    chain = structure[0][chain_id]

    chromophore = None
    residues: dict[int, object] = {}

    for res in chain:
        resname = res.resname.strip()
        resnum = int(res.id[1])
        if resname == "CRO":
            chromophore = res
        elif is_protein_residue(res):
            residues[resnum] = res

    if chromophore is None:
        raise ValueError(f"Chromophore 'CRO' not found in {pdb_path} chain {chain_id}.")

    return chromophore, residues


def res_to_1letter(res) -> str:
    """Convert residue name (including MSE) to 1-letter amino acid code."""
    return THREE_TO_ONE.get(res.resname.strip(), "X")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identify GFP chromophore contact shell and compare 1EMA vs. 2B3P."
    )
    parser.add_argument(
        "--scaffold",
        type=Path,
        default=Path("data/raw/1EMA.pdb"),
        help="Path to starting GFP scaffold PDB (default: data/raw/1EMA.pdb).",
    )
    parser.add_argument(
        "--control",
        type=Path,
        default=Path("data/raw/2B3P.pdb"),
        help="Path to experimental positive control PDB (default: data/raw/2B3P.pdb).",
    )
    parser.add_argument(
        "--chain",
        type=str,
        default="A",
        help="Target chain ID (default: A).",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
        help="Heavy-atom distance cutoff in Angstroms around CRO (default: 5.0).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/tables"),
        help="Output directory for CSV tables and ProteinMPNN fixed-position file.",
    )
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # 1. Load 1EMA and compute residue distances to chromophore (CRO)
    cro_1ema, res_1ema = extract_chain_info(args.scaffold, args.chain)
    _, res_2b3p = extract_chain_info(args.control, args.chain)

    shell_rows = []
    for resnum, res in sorted(res_1ema.items()):
        dist = min_heavy_atom_distance(res, cro_1ema)
        shell_rows.append(
            {
                "chain": args.chain,
                "resnum": resnum,
                "resname_3": res.resname.strip(),
                "aa_1": res_to_1letter(res),
                "min_dist_to_CRO_A": round(dist, 2),
                "lock_in_design": dist <= args.cutoff,
            }
        )

    shell_df = pd.DataFrame(shell_rows)
    locked_df = shell_df[shell_df["lock_in_design"]].copy()
    locked_positions = locked_df["resnum"].tolist()
    # Include chromophore position (66, formed from 65-67) explicitly for ProteinMPNN safety
    cro_pos = int(cro_1ema.id[1])
    locked_with_cro = sorted(set(locked_positions + [cro_pos]))

    # 2. Compare 1EMA vs. 2B3P (sfGFP) over shared PDB residue numbers
    shared_positions = sorted(set(res_1ema.keys()) & set(res_2b3p.keys()))
    dist_lookup = dict(zip(shell_df["resnum"], shell_df["min_dist_to_CRO_A"]))
    lock_lookup = dict(zip(shell_df["resnum"], shell_df["lock_in_design"]))

    mut_rows = []
    for pos in shared_positions:
        aa_1ema = res_to_1letter(res_1ema[pos])
        aa_2b3p = res_to_1letter(res_2b3p[pos])
        if aa_1ema != aa_2b3p:
            mut_rows.append(
                {
                    "resnum": pos,
                    "1EMA_aa": aa_1ema,
                    "2B3P_sfGFP_aa": aa_2b3p,
                    "mutation": f"{aa_1ema}{pos}{aa_2b3p}",
                    "min_dist_to_CRO_A": dist_lookup[pos],
                    "inside_locked_shell": lock_lookup[pos],
                }
            )

    mut_df = pd.DataFrame(mut_rows)

    # 3. Export reproducible outputs
    shell_csv = args.outdir / "chromophore_shell_1EMA.csv"
    mut_csv = args.outdir / "mutations_1EMA_vs_2B3P.csv"
    fixed_txt = args.outdir / "fixed_positions_proteinmpnn.txt"

    shell_df.to_csv(shell_csv, index=False)
    mut_df.to_csv(mut_csv, index=False)

    space_sep = " ".join(str(p) for p in locked_with_cro)
    chain_prefixed = " ".join(f"{args.chain}{p}" for p in locked_with_cro)
    comma_sep = ",".join(f"{args.chain}{p}" for p in locked_with_cro)

    fixed_txt.write_text(
        f"# Fixed positions for ProteinMPNN (1EMA chain {args.chain}, cutoff <= {args.cutoff} A around CRO)\n"
        f"# Total locked positions (including CRO {cro_pos}): {len(locked_with_cro)}\n\n"
        f"SPACE_SEPARATED_NUMBERS:\n{space_sep}\n\n"
        f"CHAIN_PREFIXED_SPACE (ColabDesign / ProteinMPNN):\n{chain_prefixed}\n\n"
        f"CHAIN_PREFIXED_COMMA (ColabDesign fix_pos):\n{comma_sep}\n",
        encoding="utf-8",
    )

    # 4. Print clear summary
    print("=" * 68)
    print(f"GFP CHROMOPHORE ANALYSIS | Scaffold: {args.scaffold.name} | Cutoff: {args.cutoff} A")
    print("=" * 68)
    print(f"Total protein residues in 1EMA (incl. 4 MSE->MET): {len(res_1ema)} (+ CRO at {cro_pos})")
    print(f"Residues within {args.cutoff} A of CRO: {len(locked_positions)}")
    print(f"Locked positions (+ CRO {cro_pos}): {locked_with_cro}")
    print("\nClosest 10 residues to CRO:")
    print(locked_df.sort_values("min_dist_to_CRO_A").head(10).to_string(index=False))

    print("\n" + "=" * 68)
    print(f"EXPERIMENTAL BENCHMARK: 1EMA (GFP S65T) vs. 2B3P (sfGFP)")
    print("=" * 68)
    print(f"Shared resolved positions compared: {len(shared_positions)}")
    print(f"Differences found (1EMA -> 2B3P): {len(mut_df)}")
    if not mut_df.empty:
        print(mut_df.to_string(index=False))
        n_outside = int((~mut_df["inside_locked_shell"]).sum())
        print(
            f"\nBenchmark check: {n_outside}/{len(mut_df)} sfGFP mutations lie OUTSIDE the {args.cutoff} A locked shell."
        )

    print("\nSaved outputs:")
    print(f"  - {shell_csv}")
    print(f"  - {mut_csv}")
    print(f"  - {fixed_txt}")


if __name__ == "__main__":
    main()
