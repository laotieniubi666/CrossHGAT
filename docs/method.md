# Method and implementation notes

The implementation follows the manuscript's Section 4 and Table 5: width 64, two hierarchical attention layers, eight heads, 16-dimensional metapath edge representation, bidirectional LSTM with 32 hidden units per direction, bridge cap 16, per-metapath endpoint cap 20, Adam at 3e-4, dropout 0.2, weight decay 1e-4, gradient clipping 1.0, 300 epochs and patience 30. The focal exponent is 2 and alpha is selected from 0.25, 0.5, 0.75 by validation AP with Macro-F1 as the secondary criterion. Classification thresholds are chosen separately by validation Macro-F1. Multi-task checkpoint selection averages AP across active tasks with both classes present.

## Graph operations

For each path, the loader enumerates eligible directed walks and aggregates constituent attributes by relation and path instance. Relation-specific affine projections and a learned log path-count contribution produce the edge embedding. Stable endpoint IDs determine the neighbor cap; the bridge always retains its direct counterpart and deduplicates other endpoints. The bridge cap is applied to the union of eligible source-view metapath endpoints already subject to the metapath cap. The manuscript describes relation priority and hop-distance tie-breaking; the current adapter uses stable endpoint order after direct counterpart retention. The gate includes candidate availability and confidence. Both directions consume the same pre-bridge embeddings. Empty messages preserve the residual. Semantic alternatives include global and uniform weights.

## Training

Target minibatches contain up to 256 labeled targets per active task. Complete cutoff-specific embeddings are recomputed for each optimizer step. This implementation does not use PyG neighbor subgraph sampling. Log-variance terms are bounded to [-6,6] when used. No-investment mode disables investment supervision and cross-view messages. Other matched controls retain direct counterpart features. The uncertainty weighting is an optimization device, not a calibrated uncertainty estimate.

## Controlled scenarios and evaluation

The independent generator uses BA enterprise topology, a nominal transaction motif fraction of 0.20, graph partitions in approximate 68/12/20 proportions, and fabricated-trade, related-control, repeated-receivable or mixed structural patterns. It creates a separate graph per partition with tied transaction timestamps in each snapshot. The background relation counts, auxiliary nodes, feature distributions, realized enterprise/investment prevalence and exact motif selection can differ from the study's archived experiment cohorts. For longitudinal external cohorts, supply per-cutoff snapshots and real observed prefixes. The generator is not a source of factual company or transaction labels.

Fixed-checkpoint robustness includes edge deletion, Gaussian perturbation of input numerical features (in source units), anchor removal and anchor swaps; label flips can be applied to training inputs and require a new fit. Spurious relation injection and degree-preserving anchor permutation are not implemented. The paired-cluster interval helper accepts user-supplied group identifiers. Exact external comparator versions, learned explainer baselines, detailed profiling, and source-specific benchmark construction require the corresponding source assets and experiment manifests. Bridge deletion/retention modifies only selected incoming bridge messages; direct counterpart features remain fixed.

No paper result is prepopulated. Small controlled inputs are intended for functional testing and cannot establish the manuscript's reported accuracy or operational performance.
