# Drosophila connectome analysis

This directory contains the model, training configurations, and analysis and plotting scripts for the connectome-constrained Drosophila experiments in Figures 3 and 4.

## Public data sources

- [MaleCNS v1.0 downloads](https://male-cns.janelia.org/download/) provide the whole-brain connectome, neuron annotations, neurotransmitter predictions, and SWC skeletons for morphology analyses. See the [MaleCNS atlas notice](docs/MALECNS_ATLAS_NOTICE.md) for attribution.
- [DoOR.data v2.0.1](https://cran.r-project.org/src/contrib/Archive/DoOR.data/) provides the Drosophila odor-response measurements, receptor and glomerulus mappings, and odor metadata. See also the [DoOR.data source repository](https://github.com/ropensci/DoOR.data).
- [Paper data on Figshare](https://doi.org/10.6084/m9.figshare.33394537) provides the published functional correlation (FC), structural connectivity (SC), and input similarity (IS) matrices.

## Setup

From the repository root, use Python 3.11 or later:

```bash
cd Drosophila
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

The last command lists the analysis, training, and plotting entry points.

## Running the analyses

| Task | Command | Local inputs |
|---|---|---|
| Prepare odor stimuli | `python run.py prepare-odor --help` | A preprocessed MaleCNS node table and DoOR response, mapping, and odor CSV exports |
| Train the connectome-constrained model | `python run.py train --seed 5` | The preprocessed graph, odor patterns, and initialization inputs referenced in `configs/` |
| Analyze FC and IS timing in Figure 3 | `python run.py analyze-fig3` | Baseline and dense training snapshots in `runs/` and reference files in `results/` |
| Analyze early- and late-change MBONs in Figure 4 | `python run.py analyze-early-late` | Training snapshots, probes, and reference inputs |
| Analyze structural connectivity in Figure 4 | `python run.py analyze-network --scope olfactory` | The preprocessed connectome and neuron annotations |

Paths in the configurations are relative to this directory. Training and figure generation require the corresponding local analysis inputs. The public source archives provide raw measurements, and the Figshare deposit is linked for the published matrices. This code release does not include the prepared graph arrays, training snapshots, or figure source tables required for exact numerical reproduction.
