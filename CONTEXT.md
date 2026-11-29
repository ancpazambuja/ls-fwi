# Foundation Models for Velocity-Field Latent Spaces

Domain language for the foundation-model (FM) study: training
Encoder–Generator networks on velocity-field examples, evaluating the
latent space (trivial inversion, multiscale awareness), and preparing the
rFWI loop. Companion vocabulary lives in `notebooks/data/DATA_DICTIONARY.md`
(campaign-extract specifics).

## Language

**Example**:
One velocity-field dataset item (1000 exist; item identity is stable across
all experiments).
_Avoid_: model, velocity model, sample.

**Scale version**:
One of the four blur levels of an **Example** — `true` (no smoothing),
`suave`, `suave2`, `suave3` (the project's own smoothing hierarchy, in
increasing low-pass order).
_Avoid_: model version, resolution (ambiguous — see Flagged ambiguities).

**Foundation Model (FM)**:
A trained Encoder–Generator network that embeds **Examples** into a latent
space and decodes latents back to velocity fields.
_Avoid_: model, network, deep learning model.

**FM type**:
The taxonomy of FMs: `AE_SR`, `VAE_SR`, `AE_MR_A`, `AE_MR_B`, `AE_MR_C`,
`VAE_MR_A`, `VAE_MR_B`, `VAE_MR_C` (AE/VAE × single- vs multi-resolution ×
multi-resolution pairing variant).
_Avoid_: kind, flavor, architecture (architecture — encdec/transencdec — is
a separate attribute).

**SR / MR**:
Single-resolution (trained on `true` **scale versions** only) vs
multi-resolution (trained on all four **scale versions**) training.

**Trivial inversion**:
Latent optimization against a target **Example** in model space (the
fast-fail experiment; the FWI loop replaces the model-space target with the
seismic misfit).

**Refit**:
The per-MCCV-seed FM training run that produces one **FM** (full budget,
gs-best hyperparameters) and carries the FM's **evaluation metrics**.

**Inference**:
The stage that selects the best **Refit** FMs (top-3 by primary metric,
with a robustness note when selections differ across FM types) and
analyzes their latent space (smoothness, interpolations, traversals).

**Grid search (gs)**:
The hyperparameter-search stage that produces the best configuration for
an **FM type**.

**Inversion (stage)**:
The model-space recovery analysis: **trivial inversion** sweeps over the
selected FMs and target **Examples**.

## Relationships

- An **Example** has exactly four **Scale versions**.
- All four **Scale versions** of an **Example** always fall in the same
  train/test side (split purity).
- An **FM** is produced by one **Refit** and classified by one **FM type**.
- The **Refit** stage owns the evaluation metrics; **Inference** selects
  and analyzes; **Inversion (stage)** consumes the selected FMs.
- **Trivial inversion** targets **Examples** (their `true` **scale version**
  unless stated otherwise).

## Example dialogue

> **Dev:** "The multiscale training set has 3600 items — do we evaluate on
> all of them?"
> **Domain expert:** "No — the evaluation set is the `true` **scale
> versions** of the test **Examples**; the blurred **Scale versions** are
> training material and diagnostics, not headline metrics."

> **Dev:** "This FM was trained on blurred fields — is it still the same
> **FM type**?"
> **Domain expert:** "The **FM type** says `AE_MR_A` — multi-resolution,
> variant A. The architecture (encdec) is a separate attribute."

## Flagged ambiguities

- "model" was used both for the velocity item and the neural network —
  resolved: the velocity item is an **Example**, the network is a
  **Foundation Model (FM)** (preserves the 2026-11-24 DATA_DICTIONARY
  standing rule).
- "resolution" was used both for the smoothing level of an **Example** and
  for the dataset grid resolution (`highres` in experiment names) —
  resolved: blur level of an **Example** = **scale version**; grid
  resolution stays `RES` in experiment names.
- "evaluation" was assumed to belong to the **Inference** stage —
  resolved: evaluation metrics are computed in the **Refit** stage
  (full budget, MCCV-style); **Inference** selects the best refit FMs and
  analyzes their latent space.
