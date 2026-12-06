# Data contract

Input is a JSON object with `schema` and `snapshots`. Every snapshot has a chronological `split` (`train`, `val`, `test`), numeric `cutoff`, `views`, `anchors`, and `transaction_links`. Use one consistent numeric time unit and origin across all records. The default controlled generator supplies a complete valid input example.

## Schema

The view keys are `ent`, `txn`, and `inv`. Each declares:

- `types`: available node types (including `enterprise` in enterprise/investment and `transaction` in transaction).
- `feature_dim`, `edge_feature_dim`: fixed numeric widths. Use training-derived categorical encodings, numeric quantities, and explicit availability information. Numeric node missingness is inferred from null values and appended as a mask. Edge attributes must be finite numeric vectors; encode availability explicitly where relevant.
- `relations`: directed relation vocabulary including explicit inverse relations.
- `metapaths`: list of objects containing `start_type`, `end_type`, and an ordered `relations` list.

A node record contains `id`, `type`, `observed_at`, `feature_at`, `features` and optional `supervised`, `label`, `label_at`. Only target-type nodes with `supervised=true`, a binary label and known label date enter the task loss. Transaction target nodes also require `event_time`. A supervised transaction must have a prediction snapshot at its event time. The loader excludes nodes with future observation or event times and masks features unavailable by the cutoff. A snapshot can provide a later `label_cutoff` for retrospective target adjudication; it must be chosen before experiment execution and must not expose held-out labels to fitting. For training, label availability must respect the training outcome window. Never use source IDs, motif identifiers or future evidence as numeric input features.

An edge contains `src`, `dst`, `relation`, `features`, `observed_at`, and optionally `expires_at` and `fraction`. The loader removes future and expired edges. Ownership/control thresholds are applied to `owns` and `controls`; source conversion must apply the same threshold to explicit inverse records. Source-specific edge normalization, category encoding, duplicate aggregation and type consistency must be performed upstream using training information and documented relation semantics.

An anchor contains `ent`, `inv`, `observed_at`, `provenance` (`verified` or `declared_synthetic`), optional `confidence` in [0,1] and optional `expires_at`. A verified mapping requires independently established stable registry identifiers and effective dates. Ambiguous active anchors are rejected. The input adapter is responsible for documenting the underlying verification and preserving the source manifest. A transaction link contains `txn`, `ent`, `role` (`sender` or `receiver`), `observed_at`, `provenance`. Unknown endpoints are zero-filled. Enterprise histories are sorted by event time and stable transaction identifier.

## Split and label rules

Provide non-overlapping chronological periods, or explicitly document tied cutoff boundaries. The loader checks chronological ordering of split snapshots. For entity-disjoint analysis, construct split groups over aliases and linked endpoints upstream, remove cross-partition edges and retain the split manifest. For transductive analysis, only cutoff-observable unlabeled nodes may be retained. Use `supervised=false` on all non-target nodes. The loader trusts the supplied split/target assignment and does not infer entity groups.

HAT bankruptcy is not adjudicated fraud. BankSim fraud labels describe simulated transactions. CSMAR requires provider-authorized access and does not, by itself, document investment-fraud labels. Do not assign negatives to unlabeled investment nodes. Do not redistribute restricted records. The controlled benchmark uses artificial identities and injected motif targets only.
