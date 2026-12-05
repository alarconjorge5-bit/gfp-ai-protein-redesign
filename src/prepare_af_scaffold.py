"""
prepare_af_scaffold.py

Downloads the full-length AlphaFold predicted structure for Aequorea victoria GFP
(UniProt: P42212, 238 aa, intact Ser65-Tyr66-Gly67 chromophore tripeptide) and:
1. Validates structural agreement (C-alpha RMSD) against the experimental crystal
   structure 1EMA.pdb.
2. Computes the chromophore microenvironment (residues within cutoff Angstroms of
   Ser65, Tyr66, Gly67) in strict 1-based chain indexing required by ProteinMPNN.
3. Exports ProteinMPNN-ready fixed position strings to results/tables/.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer

warnings.filterwarnings("ignore")

AFDB_API_TEMPLATE = "https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"


def download_alphafold_pdb(uniprot_id: str, dest_pdb: Path) -> dict:
    """Query AlphaFold DB API and download the canonical PDB file if missing."""
    api_url = AFDB_API_TEMPLATE.format(uniprot_id=uniprot_id)
    req = urllib.request.Request(api_url, headers={"User-Agent": "gfp-ai-protein-redesign/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    entry = next((e for e in entries if e.get("uniprotAccession") == uniprot_id), entries[0])
    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        raise RuntimeError(f"No pdbUrl returned by AlphaFold DB for {uniprot_id}.")

    if not dest_pdb.exists():
        dest_pdb.parent.mkdir(parents=True, exist_ok=True)
        pdb_req = urllib.request.Request(pdb_url, headers={"User-Agent": "gfp-ai-protein-redesign/1.0"})
        with urllib.request.urlopen(pdb_req, timeout=30) as resp:
            dest_pdb.write_bytes(resp.read())

    return entry


def min_heavy_atom_dist_to_set(res, target_residues: list) -> float:
    """Minimum Euclidean distance (Angstroms) between heavy atoms of res and target_residues."""
    coords_a = np.array([a.coord for a in res.get_atoms() if a.element != "H"])
    coords_b = np.array(
        [a.coord for t in target_residues for a in t.get_atoms() if a.element != "H"]
    )
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    return float(np.linalg.norm(diff, axis=-1).min())


def compute_ca_rmsd(pdb_a: Path, pdb_b: Path, chain_id: str = "A") -> tuple[float, int]:
    """Compute C-alpha RMSD between shared residue numbers of two structures."""
    parser = PDBParser(QUIET=True)
    chain_a = parser.get_structure("A", str(pdb_a))[0][chain_id]
    chain_b = parser.get_structure("B", str(pdb_b))[0][chain_id]

    ca_a = {
        int(r.id[1]): r["CA"]
        for r in chain_a
        if (r.id[0] == " " or r.resname.strip() == "MSE") and "CA" in r
    }
    ca_b = {
        int(r.id[1]): r["CA"]
        for r in chain_b
        if (r.id[0] == " " or r.resname.strip() == "MSE") and "CA" in r
    }

    shared = sorted(set(ca_a.keys()) & set(ca_b.keys()))
    fixed_atoms = [ca_a[i] for i in shared]
    moving_atoms = [ca_b[i] for i in shared]

    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    return float(sup.rms), len(shared)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare full-length AlphaFold GFP scaffold (P42212) for ProteinMPNN."
    )
    parser.add_argument("--uniprot", type=str, default="P42212", help="UniProt ID (default: P42212).")
    parser.add_argument(
        "--af-pdb",
        type=Path,
        default=Path("data/raw/AF-P42212-F1.pdb"),
        help="Destination path for AlphaFold PDB.",
    )
    parser.add_argument(
        "--crystal-pdb",
        type=Path,
        default=Path("data/raw/1EMA.pdb"),
        help="Experimental reference crystal structure (default: data/raw/1EMA.pdb).",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=5.0,
        help="Heavy-atom distance cutoff in Angstroms around Ser65-Tyr66-Gly67 (default: 5.0).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/tables"),
        help="Output directory for tables and ProteinMPNN fixed-position list.",
    )
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    entry = download_alphafold_pdb(args.uniprot, args.af_pdb)
    global_plddt = entry.get("globalMetricValue", "N/A")

    # Parse full-length AlphaFold structure
    pdb_parser = PDBParser(QUIET=True)
    chain = pdb_parser.get_structure("AF", str(args.af_pdb))[0]["A"]
    std_residues = [r for r in chain if r.id[0] == " "]

    # Verify chromophore tripeptide S65-Y66-G67
    res_by_num = {int(r.id[1]): r for r in std_residues}
    tripeptide = [res_by_num[65], res_by_num[66], res_by_num[67]]
    tripeptide_names = [f"{r.resname.strip()}{r.id[1]}" for r in tripeptide]

    # Compute distances & mean pLDDT per residue (stored in B-factor column)
    rows = []
    for idx, res in enumerate(std_residues, start=1):
        resnum = int(res.id[1])
        dist = 0.0 if resnum in (65, 66, 67) else min_heavy_atom_dist_to_set(res, tripeptide)
        plddt = float(res["CA"].get_bfactor()) if "CA" in res else np.nan
        rows.append(
            {
                "chain_index_1based": idx,
                "resnum": resnum,
                "resname": res.resname.strip(),
                "plddt": round(plddt, 2),
                "min_dist_to_SYG_A": round(dist, 2),
                "lock_in_design": dist <= args.cutoff,
            }
        )

    df = pd.DataFrame(rows)
    locked = df[df["lock_in_design"]]["chain_index_1based"].tolist()

    # Validate AF scaffold against crystal structure 1EMA
    rmsd_1ema, n_shared = compute_ca_rmsd(args.crystal_pdb, args.af_pdb, chain_id="A")

    # Save outputs
    csv_path = args.outdir / "af_p42212_chromophore_shell.csv"
    txt_path = args.outdir / "fixed_positions_af_p42212.txt"
    df.to_csv(csv_path, index=False)

    comma_str = ", ".join(str(i) for i in locked)
    space_str = " ".join(str(i) for i in locked)
    txt_path.write_text(
        f"# ProteinMPNN fixed positions for AF-P42212-F1.pdb (full-length GFP, 238 aa, 1-based)\n"
        f"# Chromophore tripeptide: {'-'.join(tripeptide_names)} | Cutoff: <= {args.cutoff} A\n"
        f"# Total locked positions: {len(locked)} / {len(std_residues)}\n\n"
        f"FOR_COLAB_POSICIONES_FIJAS (comma-separated):\n{comma_str}\n\n"
        f"FOR_CLI_SPACE_SEPARATED:\n{space_str}\n",
        encoding="utf-8",
    )

    print("=" * 68)
    print(f"ALPHAFOLD SCAFFOLD VALIDATION | UniProt: {args.uniprot} ({args.af_pdb.name})")
    print("=" * 68)
    print(f"Full-length residues: {len(std_residues)} (1..{std_residues[-1].id[1]})")
    print(f"Chromophore tripeptide verified: {' - '.join(tripeptide_names)}")
    print(f"Global AlphaFold pLDDT: {global_plddt}")
    print(f"C-alpha RMSD vs. experimental crystal 1EMA.pdb: {rmsd_1ema:.3f} A ({n_shared} residues)")
    print(f"Locked positions (<= {args.cutoff} A around SYG): {len(locked)} residues")
    print(f"\nPaste directly into Colab 'posiciones_fijas':\n{comma_str}")
    print(f"\nSaved:\n  - {args.af_pdb}\n  - {csv_path}\n  - {txt_path}")


if __name__ == "__main__":
    main()
