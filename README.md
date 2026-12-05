# AI-Assisted Protein Redesign & Structural Validation of GFP

> End-to-end, reproducible computational protein engineering pipeline combining **Biopython structural analysis**, **ProteinMPNN inverse folding**, **surface biophysical profiling**, and **AlphaFold 3 forward-folding self-consistency validation**.

---

## 1. Biological & Industrial Motivation
Wild-type Green Fluorescent Protein (**WT GFP**, *Aequorea victoria*, UniProt `P42212`) evolved in cold-water jellyfish and frequently misfolds or aggregates into **inclusion bodies** when overexpressed in *Escherichia coli* at 37 °C.

In industrial biotechnology and biopharmaceutical R&D, improving protein **solubility, folding robustness, and expression yield** without disrupting the active site is a core engineering task. Here, we implement a fully reproducible AI-assisted redesign workflow to optimize the solvent-exposed surface of GFP while strictly locking the chromophore microenvironment required for fluorescence, benchmarking every candidate against both **WT GFP** and the experimental gold standard **Superfolder GFP (`sfGFP`, PDB: `2B3P`)**.

---

## 2. Computational Workflow

```text
AF-P42212-F1.pdb (238 aa) + 1EMA.pdb + 2B3P.pdb (sfGFP Positive Control)
        │
        ▼  [1. src/analyze_chromophore.py & src/prepare_af_scaffold.py]
Structural QC (MSE→MET handling, AF vs. 1EMA RMSD = 0.335 Å)
Automated chromophore shell detection (<= 5.0 Å around Ser65-Tyr66-Gly67 → 28 locked positions)
        │
        ▼  [2. ProteinMPNN (v_48_020, T=0.2, omit=XC, 16 designs, cloud GPU)]
Inverse-folding sequence redesign preserving the 28-residue functional core
        │
        ▼  [3. src/evaluate_designs.py]
Shrake-Rupley SASA/RSA surface mapping + ProtParam biophysical profiling
Multi-criteria ranking vs. WT GFP & sfGFP → Top 3 candidates (Design_01, Design_03, Design_10)
        │
        ▼  [4. AlphaFold 3 Server + src/validate_structures.py]
Forward-folding 3D self-consistency (pLDDT, pTM, clashes, global & chromophore-shell Cα RMSD)
        │
        ▼
Lead Candidate Selection for Wet-Lab Validation: Design_01
```

---

## 3. Key Results

### 3.1 Scaffold Validation & Experimental Benchmark (`1EMA` vs. `2B3P` sfGFP)
* **Data hygiene (`MSE → MET`):** Crystallographic inspection of `1EMA.pdb` revealed **4 selenomethionine (`MSE`)** residues (positions 78, 88, 153, 218). Handling `MSE` explicitly prevented silent omission of key folding mutation **`M153T`** during benchmark comparison.
* **Experimental control check:** Comparing `1EMA.pdb` against `2B3P.pdb` (sfGFP, Pédelacq et al., 2006) identified **10 mutations**; **8/10** (`S30R`, `Y39N`, `F99S`, `N105T`, `M153T`, `V163A`, `I171V`, `A206V`) lie **outside** the 5.0 Å chromophore shell (7.4–15.7 Å from `CRO`), confirming that locking the inner 5.0 Å pocket preserves fluorescence chemistry while leaving the folding/solubility landscape open to redesign.
* **Full-length scaffold validation:** Because `1EMA.pdb` has a cyclized `CRO` residue replacing positions 65–67, sequence redesign used the full-length 238-aa AlphaFold DB structure (`AF-P42212-F1.pdb`, global pLDDT **96.62**, intact `Ser65-Tyr66-Gly67`), which aligns to crystal `1EMA.pdb` with **Cα RMSD = 0.335 Å** across all 225 shared residues.

### 3.2 Sequence Redesign & Biophysical Surface Profiling
All **16/16** ProteinMPNN designs (`v_48_020`, `T=0.2`, `omit=XC`) achieved **100% conservation (28/28)** of the locked chromophore shell and eliminated the solvent-exposed free cysteine (`C48`) while preserving buried `C70`.

![Biophysical Benchmark](results/figures/fig1_biophysical_benchmark.png)

Using Shrake-Rupley Relative Solvent Accessibility (**RSA**, Tien et al., 2013; buried core `< 20%`, exposed surface `≥ 20%`), ProteinMPNN focused mutations strongly on the protein exterior (**42.3%** surface mutation rate vs. **19.3%** buried core and **0.0%** locked shell):

![Core vs Surface Redesign](results/figures/fig2_core_vs_surface_redesign.png)

| Variant | Category | MPNN Score ↓ | Seq. Identity | Met1 Preserved | Cysteines | Surface Hydrophobic (%) ↓ | Surface Charged (%) ↑ | GRAVY ↓ | Instability Index (<40) | Net Charge (pH 7.4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WT_GFP_P42212` | WT Control | 1.0043 | 100.0% | Yes | 2 | 21.9% | 41.2% | -0.521 | 31.06 | -8.45 |
| `sfGFP_2B3P_Ctrl` | Positive Control | — | 95.0% | Yes | 2 | 19.3% | 43.0% | -0.544 | 25.98 | -6.44 |
| **`Design_01`** | **Lead Candidate** | **0.6658** | **75.6%** | **Yes** | **1** | **13.2%** | **49.1%** | **-0.574** | **31.87** | **-7.50** |
| `Design_03` | Top 3 Candidate | 0.6689 | 72.3% | Yes | 1 | 13.2% | 50.0% | -0.645 | 39.22 | -8.46 |
| `Design_10` | Top 3 Candidate | 0.6429 | 72.3% | Yes | 1 | 15.8% | 45.6% | -0.595 | 30.87 | -1.51 |

### 3.3 AlphaFold 3 Structural Self-Consistency Validation
The top 3 multi-criteria candidates (`Design_01`, `Design_03`, `Design_10`) were forward-folded independently using **AlphaFold 3** (`alphafoldserver.com`) and superimposed against the WT scaffold (`AF-P42212`), crystal GFP (`1EMA`), and crystal sfGFP (`2B3P`):

![AlphaFold 3 Self-Consistency](results/figures/fig3_alphafold3_self_consistency.png)

| Candidate | Mean pLDDT (All) | Mean pLDDT (β-barrel) | Mean pLDDT (Chromophore Shell) | AF3 pTM | Clashes | Cα RMSD vs. AF-WT (β-barrel) | Cα RMSD vs. Crystal `1EMA` | Cα RMSD vs. `sfGFP 2B3P` | Chromophore Shell RMSD (28 res) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Design_01`** | **96.06** | **96.70** | 93.53 | **0.93** | 0 | **0.211 Å** | **0.342 Å** | 0.869 Å | **0.318 Å** | ✅ |
| `Design_03` | 95.81 | 96.27 | 93.20 | 0.92 | 0 | 0.218 Å | 0.373 Å | 0.880 Å | 0.249 Å | ✅ |
| `Design_10` | 96.05 | 96.55 | **93.91** | **0.93** | 0 | **0.211 Å** | **0.341 Å** | **0.860 Å** | **0.239 Å** | ✅ |

All 3 designs pass stringent sub-Ångström self-consistency thresholds (**pLDDT > 96** in the β-barrel, **pTM ≥ 0.92**, **0 clashes**, and **0.24–0.32 Å RMSD** across the 28-residue chromophore pocket) despite changing **24–28%** of the protein sequence. Notably, AlphaFold 3 also predicts increased local ordering at the C-terminal tail (residues 230–238, pLDDT ~85–90 vs. ~63 in WT GFP).

---

## 4. Lead Candidate Selection & Critical Discussion

**Selected Lead Candidate for Wet-Lab Expression: `Design_01`**
* **Why `Design_01` over `Design_03`?** Both reduce exposed surface hydrophobicity dramatically (**21.9% → 13.2%**, outperforming even `sfGFP`'s 19.3%), but `Design_03` approaches the Guruprasad instability threshold (`39.22` vs. cutoff `40.0`), whereas `Design_01` maintains a comfortable stability margin (`31.87`) and higher AlphaFold 3 confidence (`pLDDT 96.70`, `pTM 0.93`).
* **Why `Design_01` over `Design_10`?** Although `Design_10` has a slightly lower ProteinMPNN score (`0.6429`) and chromophore-shell RMSD (`0.239 Å`), its predicted isoelectric point (`pI = 6.72`, net charge `-1.51` at pH 7.4) lies close to physiological pH, increasing the risk of **isoelectric precipitation** in standard *E. coli* expression/lysis buffers. `Design_01` retains strong electrostatic repulsion (`pI = 5.67`, net charge `-7.50` at pH 7.4), closely matching WT GFP and sfGFP.

### Honest *In Silico* Limitations & Next Wet-Lab Steps
* **Limitations:** Sequence- and structure-based *in silico* metrics predict backbone foldability and surface solubility, not post-translational **chromophore maturation kinetics** or **quantum yield**, which remain sensitive to long-range electrostatic shifts.
* **Recommended experimental validation:** Gene synthesis and expression in *E. coli* BL21(DE3) at 37 °C alongside WT GFP and sfGFP controls, followed by soluble/insoluble fractionation (SDS-PAGE), fluorescence excitation/emission spectra (488/509 nm), and thermal melting ($T_m$) via nanoDSF.

---

## 5. Repository Structure & Reproducibility

```text
gfp-ai-protein-redesign/
├── data/
│   ├── raw/          # 1EMA.pdb, 2B3P.pdb, AF-P42212-F1.pdb
│   ├── designs/      # ProteinMPNN outputs (gfp_proteinmpnn_designs.fasta / .csv)
│   └── predicted/    # AlphaFold 3 top models (Design_01/03/10_af3.cif & _summary.json)
├── src/
│   ├── analyze_chromophore.py   # 1EMA chromophore shell & 1EMA vs. 2B3P benchmark
│   ├── prepare_af_scaffold.py   # Download AF-P42212-F1, validate vs. 1EMA, export 1-based fixed positions
│   ├── evaluate_designs.py      # Shrake-Rupley RSA, ProtParam profiling, Top-3 ranking & Figs 1–2
│   └── validate_structures.py   # AlphaFold 3 extraction, pLDDT/RMSD validation & Fig 3
├── results/
│   ├── figures/      # High-resolution (300 DPI) benchmark & validation figures
│   └── tables/       # Reproducible CSV tables & fixed-position files
├── environment.yml   # Lightweight reproducible Conda/Mamba environment
└── README.md
```

### Run the full local analysis pipeline
```bash
# 1. Create and activate lightweight environment
mamba env create -f environment.yml
mamba activate gfp-redesign

# 2. Structural benchmark & AlphaFold scaffold preparation
python src/analyze_chromophore.py
python src/prepare_af_scaffold.py

# 3. Biophysical evaluation of ProteinMPNN designs (generates Figs 1–2 & Top 3 FASTA)
python src/evaluate_designs.py

# 4. AlphaFold 3 structural self-consistency validation (generates Fig 3 & summary CSV)
python src/validate_structures.py
```

### ProteinMPNN Cloud Parameters Used (for exact reproducibility)
* **Model:** `dauparas/ProteinMPNN` (`vanilla_model_weights/v_48_020.pt`)
* **Input scaffold:** `data/raw/AF-P42212-F1.pdb` (Chain `A`, 238 aa)
* **Sampling:** `num_seq = 16`, `temperature = 0.2`, `omit_AA = XC`
* **Fixed positions (28 residues, ≤ 5.0 Å around `Ser65-Tyr66-Gly67`):** `42, 44, 46, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 92, 94, 96, 112, 121, 145, 148, 150, 165, 183, 203, 205, 220, 222`

---

## 6. References
1. Pédelacq, J. D., Cabantous, S., Tran, T., Terwilliger, T. C., & Waldo, G. S. (2006). *Engineering and characterization of a superfolder green fluorescent protein.* Nature Biotechnology, 24(1), 79–88.
2. Jumper, J., et al. (2021). *Highly accurate protein structure prediction with AlphaFold.* Nature, 596, 583–589.
3. Dauparas, J., et al. (2022). *Robust deep learning–based protein sequence design using ProteinMPNN.* Science, 378(6615), 49–56.
4. Abramson, J., et al. (2024). *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* Nature, 630, 493–500.
5. Tien, M. Z., Meyer, A. G., Sydykova, D. K., Spielman, S. J., & Wilke, C. O. (2013). *Maximum allowed solvent accessibilities of residues in proteins.* PLoS ONE, 8(11), e80635.
