# CrossHGAT

**Cross-Network Heterogeneous Graph Attention Networks for Financial Fraud Detection in Corporate Supply Chains and Investment Networks**

CrossHGAT is a PyTorch research software package for conditional risk screening across enterprise, transaction and investment graphs. It combines typed metapath attention, entity-conditioned semantic aggregation, anchor-restricted bidirectional message exchange, temporal transaction pooling and masked multi-task objectives.

## Highlights

- Sparse, target-normalized multi-head attention with typed edge attributes and path counts.
- Cross-Graph Bridging Attention Module (CGBAM) with separate directional projections, deterministic candidate caps and entity-specific residual gates.
- Cutoff-aware graph snapshots, deterministic partial entity correspondences and transaction-prefix BiLSTM pooling.
- Full binary focal loss, uncertainty-inspired task weighting and missing-label masks.
- Validation-only checkpoint and threshold selection, seed sweeps, matched fusion controls, prediction exports and bridge-message fidelity diagnostics.

## Installation

Python 3.10 or newer is required. Install an appropriate PyTorch build for your CPU or CUDA environment, then install the package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m pytest -q
```

## Quick start

Generate an independent controlled graph collection and train a model:

```bash
python -m crosshgat.controlled --scenario mixed --seed 42 \
  --entities 1050 --transactions 2100 --output data/mixed.json
crosshgat train --data data/mixed.json --config configs/reference.json \
  --seed 42 --device cpu --output runs/mixed/42
```

For a small functional check, use 40 entities, 70 transactions and `--epochs 2`. CUDA is supported through `--device cuda` when the installed PyTorch build supports it.

The controlled generator produces artificial entities and motif labels for software development. Its background features, split construction and motif injection are independently specified. It is not an archived collection of the study's experiment inputs.

## External data

Convert authorized source records into the cutoff-snapshot contract documented in [docs/data_contract.md](docs/data_contract.md). HAT bankruptcy and BankSim transaction fraud are separate native tasks; CSMAR investment records are auxiliary evidence unless an independent task label is supplied. The package does not infer corporate identity from coincident source identifiers. Unverified joins must be omitted or explicitly declared artificial. No restricted source records are distributed.

## Training and analysis

```bash
python scripts/run_suite.py --data data/mixed.json --suite seeds --output runs/seeds
python scripts/run_suite.py --data data/mixed.json --suite fusion --output runs/fusion
python scripts/run_suite.py --data data/mixed.json --suite components --output runs/components
crosshgat explain --data data/mixed.json --checkpoint runs/mixed/42/model.pt \
  --snapshot 2 --view ent --target test-ent0 --ranking score
python scripts/evaluate_perturbations.py --data data/mixed.json \
  --checkpoint runs/mixed/42/model.pt --output runs/perturbations.json
```

Each training run stores a checkpoint, training history, data SHA-256 manifest, per-target predictions and computed metrics. The seed suite summarizes sample means and standard deviations. Explanation scores describe model message reliance; they do not establish causation or misconduct.

## Implementation scope

Version 0.1.0 is a newly authored implementation of the manuscript methodological description supplied with the project. The original experiment source tree, original source snapshots, split manifests, weights and execution logs were not supplied. The reference configuration follows manuscript Table 5; unspecified engineering choices are documented in [docs/method.md](docs/method.md). The package uses native PyTorch rather than PyG and evaluates target minibatches over complete cutoff snapshots. It does not include the external baseline implementations, the unified-heterograph comparator, provider-specific extraction scripts, the original controlled generator, or optimized large-graph neighbor sampling. The bridge diagnostics implement random, attention and message-magnitude rankings, not the external GNNExplainer/PGExplainer training protocols. The package has undergone CPU unit and small end-to-end checks. Published numerical results have not been independently verified with this code. No reported metric is embedded as an output target.

## Citation and use

See `CITATION.md` for the associated manuscript. Software attribution and licensing for public distribution should be confirmed by the rights holder. Risk-screening outputs require independent human review and are not proof of fraudulent conduct.
