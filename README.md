# Hybrid method of node split algorithm

## Overview
This repository contains the code for the `nodesplit-hybrid` project. The project implements hybrid node-splitting constructions for citation network analysis, combining bibliographic coupling (BC), co-citation (CC), and direct citation (DC) for community detection in academic citation networks.

## Project Description
The project analyzes citation networks from the Microsoft Academic Graph (MAG) dataset using node-splitting techniques:
- **BC (Bibliographic Coupling)**: papers that cite similar references
- **CC (Co-citation)**: papers that are cited together
- **DC (Direct Citation)**: direct citation relationships
- **Hybrid approaches**: combinations of BC, CC, and DC

## Dependencies

### Python Environment
**Required Version**: Python 3.9+ (notebooks tested with Python 3.12.9)

### Essential Scientific Computing Stack
```python
# Core computation and data manipulation
pandas>=1.3.0                 # Data manipulation and analysis
numpy>=1.21.0                 # Numerical computing

# Graph analysis and network science
python-igraph>=0.9.0          # Fast graph processing (igraph)
leidenalg>=0.8.0              # Leiden clustering algorithm

# Clustering evaluation
clusim>=0.3.0                 # Clustering similarity metrics (NMI calculation)

# Visualization
matplotlib>=3.4.0             # Plotting and visualization

# Progress tracking and parallel processing
tqdm>=4.62.0                  # Progress bars (tqdm.notebook for Jupyter)

# Jupyter environment
jupyter>=1.0.0                # Notebook environment
ipykernel>=6.0.0              # IPython kernel
```

### Software versions used for the revision runs
- **Leiden runs** (`rerun_leiden_joi.py`, `rerun_leiden_hybrid_r2.py`, `run_cpm.py`, `seed_check.py`, `old_clu_nmi.py`, and the other Leiden-based scripts): leidenalg 0.11.0, python-igraph 1.0.0, clusim 0.4, numpy 1.24.3, scipy 1.10.1, scikit-learn 1.2.2.
- **SIGN runs** (`run_sign_joi.py`, `run_sign_joi_lowmem.py`, `run_sign_pseudo.py`, `run_sign_channels.py`, `run_sign_channels_blockprop.py`, `recover_sign_channels.py`): torch 2.5.1, faiss 1.12.0, clusim 0.4, numpy 1.26.4, scipy 1.16.0, scikit-learn 1.9.1.

## Data Requirements

### Microsoft Academic Graph (MAG) Dataset
The project processes large-scale citation data from MAG:
- **Papers.txt**: paper metadata
- **PaperReferences.txt**: citation relationships
- **FieldsOfStudy.txt**: academic field classifications
- **PaperFieldsOfStudy.txt**: paper-field associations

We used the MAG dump of Oct 3, 2019 in this study. The MAG data and the files derived from them are not included in this repository.

### Expected Data Structure
```
MAG_dataset/
├── mag/
│   ├── Papers.txt
│   └── PaperReferences.txt
└── advanced/
    ├── FieldsOfStudy.txt
    └── PaperFieldsOfStudy.txt
```

## Repository layout
```
./                        notebooks 00-08 (run from the repository root)
./Revision_Script/        scripts added during the revisions
./SubmissionFigures/
    Original/             figure notebooks of the original submission
    R1/                   figure notebooks of the first revision
    R2/                   figure notebooks of the second revision
```

## Notebooks

1. `00_Preprocess_*.ipynb`: data preprocessing
2. `01_HybridBC-CC-DC*.ipynb`: main hybrid clustering
3. `02_NMI_TEST.ipynb`: clustering evaluation
4. `03_Preprocess_GetCitationCounts.ipynb`: in-field citation counts
5. `04_NMI_TEST_BY_METADATA*.ipynb`: evaluation by citation quartile and metadata
6. `05_DC*.ipynb`: direct citation analysis and paper-node granularity
7. `06_HybridBC-CC-DC-email_dataset.ipynb`: hybrid construction on the email network (not reported in the manuscript)
8. `07_*.ipynb`: first-revision analyses (ARI, NMI, SIGN, cluster counts, topology, wall time, and cluster generation for the email and Wikipedia networks; only the Wikipedia network is reported in the manuscript)
9. `08_R_JOI_*.ipynb`: first-revision analyses (change in NMI, journal ISSN matching for the SCImago labels)

## Revision scripts

Run each script from the repository root, for example `python Revision_Script/rerun_leiden_hybrid_r2.py`, so that the data paths and the imports between scripts resolve.

| Script | Produces |
|---|---|
| `rerun_leiden_joi.py` | Leiden rerun of the direct-citation constructions (DC-T1 directed and undirected, DC-T2), with paper-node granularity and optional removal of zero-weight edges (Section 5, Appendix A) |
| `rerun_leiden_hybrid_r2.py` | Hybrid BC-CC-DC under matched direction, Type 1 undirected and Type 2 (Appendix A, Figure A.1); with `--peak-only`, the memory while the graph is built and the peak memory of each construction (Table C.5) |
| `fig4_summary.py` | Mean difference in NMI and win rate over the shared granularity range for the constructions of Figure 4 (Section 4) |
| `seed_check.py` | Run-to-run variation of Leiden on the hybrids (Appendix A) |
| `old_clu_nmi.py` | Re-evaluation of the original partitions behind Figure 4 with the current label loader |
| `run_cpm.py` | CPM (Constant Potts Model) runs, to test the Type 2 result under a null model without a degree term (Appendix B) |
| `score_cpm_clu.py` | Scores of the CPM partitions computed from their `.clu` files |
| `quartile_nmi.py` | NMI by in-field citation quartile, recomputed on the rerun partitions (Figure 7, Table A.4) |
| `quartile_check.py` | Composition of the citation quartiles used in Figure 7 and Table A.4 |
| `cocluster_fraction.py` | Share of same-field citation pairs placed in the same cluster, by granularity, for DC-T1 and DC-T2 (Figure 8) |
| `cluster_size_profile.py` | Cluster size distributions at matched granularity (Section 6) |
| `pseudo_assignment.py` | Where pseudo-nodes end up relative to the clusters of their two papers (Figure 9) |
| `attach_exact_dq_audit.py` | Exact modularity-change audit of pseudo-node attachment on a Barabási-Albert network, for RB and CPM (Section 6) |
| `penalty_vs_gain.py` | Gain and penalty terms of pseudo-node attachment on the real data (Table 3, Table A.2) |
| `nmi_scimago.py` | NMI against SCImago journal categories, reusing the saved partitions (Section 7.1) |
| `run_sign_joi.py` | SIGN rerun on the direct-citation constructions, replacing the original run whose type-feature input was degenerate (Section 7.3) |
| `run_sign_joi_lowmem.py` | Low-memory variant of `run_sign_joi.py` with identical results |
| `run_sign_pseudo.py` | SIGN with pseudo-nodes included in the clustering step (Section 7.3) |
| `sign_degeneracy.py` | Check that the original DC-T1 SIGN embedding was degenerate |
| `score_sign.py`, `score_sign_par.py` | NMI and paper-node granularity of the SIGN partitions; the second is a parallel version |
| `run_sign_channels.py` | Channel-separated and hybrid readings of the node split construction with SIGN, against the citation network; label NMI, share of the cross-layer term, and agreement between methods (Section 7.4, Appendix D) |
| `run_sign_channels_blockprop.py` | Variant of `run_sign_channels.py` that propagates in blocks to fit GPU memory, used for Mathematics at 48 feature dimensions |
| `recover_sign_channels.py` | Rebuilds the outputs of `run_sign_channels.py` from its log and saved partitions |
| `gcc_test.py` | Node and edge counts by layer, giant component size, and zero-weight edges of each construction |
| `measure_cost.py` | Transformed node and edge counts, preprocessing time and clustering time of each construction (Table C.5) |

## Output Files

The project generates various output files:
- `./Processed_data/*.tsv`: processed MAG data
- `./Cluster_out*/*.clu`: clustering results
- `./MAG_L2_Similarity/*.tsv`: NMI evaluation results
- `./JOI_R2/`: results of the second revision
- `./SubmissionFigures/`: submission-ready figures
