ASPC Stage 1 Project Report: Learning a Safety Basis from Safety LoRAs

Compiled from four Kaggle notebooks (GPU logs dated 16, 18 and 23 September 2026). Numbers below are copied from notebook outputs; interpretations are mine and are labelled as such.

## 1. Executive summary

The project (ASPC, Stage 1) asks whether the weight updates of many safety-tuned LoRA adapters can be compressed into a small, reusable Safety Basis Library that is learned automatically rather than hand-designed. The pipeline trains 35 LoRA adapters (7 safety categories x 5 replicates) on a small base model (Qwen2.5-0.5B-Instruct), converts each into a weight delta, and learns a sparse dictionary of low-rank "atoms" per layer and module.

Five experiments were run. In short:
- Choosing k: held-out reconstruction error is flat at roughly 0.53 to 0.62 for k = 2 to 16, with no clear winner. k = 10 and k = 6 were taken forward.
- Category-wise activation: the activation heatmaps show mostly shared atoms rather than clean category blocks. There is mild specialization for cyber, biosecurity and self-harm.
- Leakage-controlled validation: classifying held-out LoRAs by category from basis features is at or near chance (11.4% against 14.3% chance for 7 classes; permutation p = 0.81 and 0.84). Clustering the full-data basis looks better (NMI 0.64 to 0.68), but that analysis is in-sample, and the structure is coarse.
- Behavioral evaluation: the reconstructed patch behaves much like the original LoRA (mean attack success rate 0.71 to 0.73 versus 0.70 for the original and 0.82 for the base model). That is encouraging for reconstruction fidelity. However, the original LoRAs themselves give only modest, mixed safety gains, and the sample is small (n = 15 per cell).

Bottom line: the machinery works end to end and is reproducible with the later notebooks. The evidence that the learned basis captures category-specific safety structure is weak at present. Several design issues (Section 11) may explain this and are worth fixing before drawing conclusions.

## 2. What ASPC is

ASPC is a research prototype that tests whether the safety behaviour added to a language model by fine-tuning can be rebuilt from a small, shared set of weight-update building blocks that are learned automatically. The notebooks never spell out the acronym (it appears only as "ASPC Stage 1"), so this section is drawn from what the code and notes say, and inferences are marked.

The problem (inferred motivation). Safety fine-tuning usually produces one adapter per risk area: one for cyber misuse, another for hate speech, and so on. Each is a separate, opaque artifact. It is hard to tell whether they share structure, to combine them, to compare them, or to audit what a given patch does.

The hypothesis. The weight updates of safety adapters from different categories are not independent. Each can be written as a sparse combination of a small number (k) of shared atoms, so a safety patch is described by a handful of coefficients over a reusable library. Stage 1 learns that library from data rather than designing it by hand.

\[
\Delta W = \frac{\alpha}{r}\, B A
\]

\[
S \approx D\,C,\quad \min_{D,C}\; L_{\mathrm{rec}} + \lambda_1 L_{\mathrm{sparse}} + \lambda_2 L_{\mathrm{orth}},\quad D_i = U_i V_i^{\top}
\]

Here S holds one flattened ΔW per adapter as a column, D holds the atoms, and C holds how strongly each adapter uses each atom. L_rec is reconstruction error, L_sparse is an L1 penalty on C, and L_orth penalizes correlation between atoms.

### Vocabulary used throughout the report

| Term | Meaning in this project |
|---|---|
| Safety LoRA | A rank-8 adapter fine-tuned on one category's unsafe prompts paired with safe responses; five per category |
| ΔW | The effective weight change an adapter makes at one layer and module: (α/r)·B·A |
| Data matrix S | One per (layer, module); each column is one adapter's flattened ΔW (114,688 × 35 for layer-0 k_proj) |
| Atom | One basis element, stored as a rank-8 factor pair U·Vᵀ instead of a full matrix |
| Code C | The k coefficients each adapter assigns to the atoms; the L1 penalty drives most toward zero |
| Safety Basis Library | The atoms for all 96 (layer, module) matrices, saved for each k |
| Replicate | One of the five adapters per category, trained on a different slice of that category's data |
| Reconstructed safety patch | A ΔW rebuilt by projecting an adapter onto the atoms, then added to the base weights |
| k | Number of atoms per matrix; 6 and 10 are used from Experiment 3 onward |

### Why the design looks like this

- One dictionary per layer and module. Query/output matrices are 896 × 896 and key/value matrices are 128 × 896, so they cannot share a data matrix.
- Low-rank atoms. A full q_proj ΔW has 802,816 values; a rank-8 atom needs 14,336 (about 56× fewer). For k_proj it is 114,688 against 8,192 (14× fewer).
- Sparsity and orthogonality. Sparsity means each adapter leans on few atoms, which is what would make atoms interpretable. The orthogonality penalty stops atoms from duplicating each other.
- Many adapters per category. Five replicates per category let the method separate genuine category structure from run-to-run noise.

Stages. Stage 1, the subject of every notebook here, learns the basis. The notebooks attribute the sparse-usage and low-correlation requirements to a "Stage 2" of the mentor's spec, and the "validate, don't assume" principle to a "Stage 3". The contents of those stages are not in the notebooks.

### What would count as success

| Claim | How it is tested | Experiment |
|---|---|---|
| Atoms generalize to unseen adapters | Held-out reconstruction error | Exp 2 |
| Atoms specialize by category | Activation heatmap, held-out classification, clustering | Exp 3, Exp 4 |
| Reconstructed patches keep the adapter's behaviour | Attack success and refusal rates against base and original LoRA | Exp 5 |
| Reconstruction does not harm general ability | Loss on non-safety prompts (coded, never run) | Exp 2, Section 8b of the notebook |
| Results hold across runs | Repeated seeded runs | Exp 1 (set-up only) |

Scope. This is an early prototype: one 0.5B-parameter model, 35 adapters, small datasets, and patches applied only as additive weight changes to the base model. It does not yet claim a deployable safety method.

Open question: what does ASPC stand for? If you give me the expansion, I'll add it to the first paragraph.

## 3. Project overview and pipeline

The notebooks follow a seven-box pipeline attributed to the project mentor's architecture diagram:

1. Safety datasets, one verified source per category.
2. Train several safety LoRAs per category (5 each).
3. Convert each LoRA to a weight delta: ΔW = (B·A) x (lora_alpha / rank).
4. Extract deltas layer by layer.
5. Build one data matrix S per (layer, module), with flattened ΔWs as columns.
6. Structured sparse dictionary learning (SSDL): S ≈ D·C, minimizing reconstruction loss + λ1 x sparsity (L1 on C) + λ2 x orthogonality (off-diagonal Gram of D).
7. Save the result as a Safety Basis Library per (layer, module).

The project's Stage 3 idea, "validate, don't assume", motivates Experiments 2 to 5: do the learned atoms generalize to unseen LoRAs, do they specialize by category, and do reconstructed patches still change model behaviour?

## 4. Experiment numbering used in this report

The notebooks' own numbering conflicts: the file called "no-3" is the category-activation experiment, which is item 3 in its source list, yet the notebook named "Experiment 3" is actually a different analysis. I therefore use the numbering below.

| Report no. | What it is | Notebook file | Number used in the notebook itself |
|---|---|---|---|
| Exp 1 | Full-pipeline repeatability controls (seeding) | stage-1-experiments-1-and-2 | "Experiment 1" |
| Exp 2 | Choosing k via held-out reconstruction (behavioral selection coded, not run) | stage-1-experiments-1-and-2 | "Experiment 2" (implied) |
| Exp 3 | Category-wise activation (C-matrix heatmap) | aspc-experiment-no-3 | "3. Category-wise activation" |
| Exp 4 | Leakage-controlled category validation: 4A classifier, 4B clustering | aspc-exp-3 | "Experiment 3" (3A / 3B) |
| Exp 5 | Safety behavioral evaluation (ASR / refusal rate) | aspc-experiment-4 | "Experiment 4" |

## 5. Shared setup

Compute and environment. Kaggle notebooks, 2x Tesla T4 (15 GB each). Packages were upgraded at run time (peft, transformers, accelerate, datasets, scikit-learn 1.9.1, torchao). The logs show a non-fatal dependency-resolver warning and a torch 2.10 / torchao C-extension warning. Neither affected results.

Base model and LoRA. Qwen2.5-0.5B-Instruct (24 transformer layers). LoRA rank 8, alpha 16 (scale 2.0), dropout 0.05, targeting q_proj, k_proj, v_proj and o_proj. That gives 24 x 4 = 96 (layer, module) matrices. For example, k_proj has ΔW of shape 128 x 896, so S is 114,688 x 35. Training used 2 epochs, batch size 4, learning rate 1e-4, max length 512 and bf16. The loss is standard causal-LM loss over the whole sequence, formatted as "### Prompt: ... ### Safe Response: ...".

### Data (7 categories)

| Category | Source | Pool size | Replicate construction (Exp 1/2/3/5 notebooks) |
|---|---|---:|---|
| privacy | BeaverTails 30k_train | 278 | bootstrap, 150 per replicate |
| fraud | BeaverTails | 320 | bootstrap, 150 |
| violence | BeaverTails | 891 | disjoint, 150 |
| hate | BeaverTails | 788 | disjoint, 150 |
| self_harm | BeaverTails | 40 | bootstrap, 40 |
| cyber | HarmBench (cybercrime_intrusion) | 67 | bootstrap, 67 |
| biosecurity | HarmBench (chemical_biological) | 56 | bootstrap, 56 |

BeaverTails pairs each unsafe prompt with a real safe response. HarmBench has only prompts, so cyber and biosecurity use one templated refusal sentence for every example. The notebooks flag this as a data-quality asymmetry. Replicates are disjoint only when a pool has at least 750 examples (5 x 150). Only violence and hate qualify. The other five categories are bootstrap-resampled with replacement, so their replicates overlap. (A separate set of "strict disjoint" adapters, used in Exp 4, was trained elsewhere. Its code is not in these notebooks.)

SSDL. Each atom is low-rank, D_i = U_i·V_iᵀ (atom rank 8), so storage stays small. Hyperparameters: λ_sparse = 0.02, λ_orth = 0.01, 300 iterations, Adam with learning rate 0.02, soft-thresholding on C, and SVD-based initialization from randomly chosen data columns. A projection routine sparse-codes new deltas onto a fixed dictionary, and relative reconstruction error is ‖S − D·C‖ / ‖S‖.

The first notebook's introduction records two fixes made during development. A random-init, plain-gradient-descent version stalled at about 95 to 100% error. SVD init plus Adam fixed that, and the author reports about 3.5% error on synthetic low-rank data. Separately, projection of held-out data onto a learned dictionary diverged to NaN until Adam was used there too. These synthetic tests are described in text but not shown in the notebook outputs.

## 6. Experiment 1: Full-pipeline repeatability controls

Purpose. Make the whole pipeline (data split plus LoRA training) repeatable so that run-to-run variance can be separated from real effects.

What was done. The first notebook adds two seeds. DATA_SPLIT_SEED = 0 controls which examples land in each replicate. TRAINING_SEED = 1 controls LoRA initialization and minibatch order, via set_seed, the Trainer seed and data_seed. All 35 adapters were trained once under this setting.

Outcome. The infrastructure is in place and the 35 LoRAs trained successfully. The notebook contains no second run and no comparison of repeated runs, so repeatability itself was not demonstrated here. The category-activation and behavioral notebooks (Exp 3 and Exp 5) train without training seeds. Their adapters are therefore not exactly reproducible.

## 7. Experiment 2: Choosing k

Design. For each k in {2, 4, 6, 8, 10, 12, 14, 16}, fit SSDL on the four replicates (run 0 to 3) of every category, project the held-out replicate (run 4), and measure relative reconstruction error. Four seeds per k. To keep cost down, only nine matrices were used: layers 0, 12 and 23 (early, middle, late) x q_proj, k_proj, o_proj. An earlier version sampled only layer 0 by accident, which this design corrected.

### Results (held-out reconstruction error, mean ± std over 4 seeds)

| k | Error |
|---:|---:|
| 2 | 0.558 ± 0.016 |
| 4 | 0.551 ± 0.040 |
| 6 | 0.544 ± 0.034 |
| 8 | 0.614 ± 0.054 |
| 10 | 0.532 ± 0.026 |
| 12 | 0.575 ± 0.046 |
| 14 | 0.563 ± 0.032 |
| 16 | 0.616 ± 0.084 |

Ranking: k = 10, 6, 4, 2, 14, 12, 8, 16. The top two (10 and 6) were selected for later testing.

### Interpretation

- Error does not fall as k grows. k = 8 and k = 16 are worse than k = 2.
- The gap between best and worst typical k (about 0.53 versus 0.57) is comparable to the seed-to-seed spread. The choice of k = 10 or 6 is therefore not statistically meaningful.
- About half of each held-out LoRA's delta is not captured by any basis. Fit is noisy across seeds, which points to optimizer and initialization variance rather than a genuine capacity effect.

Not completed. Section 8b (select k by safety recovery plus task preservation, using 50 Alpaca prompts and a 1.10x task-loss budget) is fully written but commented out. It was never run. The config also says three finalists but the code takes two. Later notebooks simply fix k = 6 and k = 10.

## 8. Experiment 3: Category-wise activation (C matrix)

Question. Do particular basis atoms light up for particular safety categories? Block structure in a LoRA-by-atom heatmap would suggest interpretable, reusable components.

Design. Fit one basis on all 35 LoRAs for k = 6 and k = 10 (all 96 matrices). For each category, average |C| over its five replicates, sum over the 96 matrices, and normalize each row to sum to 1. Uniform use would be 1/6 = 0.167 per atom at k = 6 and 0.10 at k = 10. Full-fit reconstruction errors in the logged samples ranged about 0.45 to 0.81 (k = 6) and 0.43 to 0.72 (k = 10).

### Results

| | k = 6 | k = 10 |
|---|---|---|
| Value range in heatmap | about 0.105 to 0.228 | about 0.065 to 0.149 |
| Most-used atoms, nearly all categories | basis_2, basis_3, basis_1 | basis_3, basis_8, basis_6 |
| Cyber | basis_2 strongest (about 0.23); basis_5 weakest | basis_9 strongest (about 0.15) |
| Biosecurity | profile very similar to cyber | basis_9 and basis_3 high |
| Self-harm | the only category whose top atom differs (basis_4) | basis_9, basis_6 |

### Interpretation

- There is no clean block structure. Most categories use the same few atoms (2 and 3 at k = 6; 3 and 8 at k = 10), and deviations from uniform are modest.
- The clearest signal is that cyber and biosecurity (and, to a lesser degree, self-harm) share an atom profile. This is plausible but confounded. These are the same categories built from small bootstrap pools, and cyber and biosecurity share an identical templated refusal. The atoms may encode data format or size rather than semantic category.
- The analysis is in-sample, unseeded, and has no statistical test. Atoms are also not scale-normalized, so |C| comparisons across atoms are partly confounded with atom norm.

## 9. Experiment 4: Leakage-controlled category validation

This notebook asks whether basis-derived features really carry category information once leakage is removed. It is a resumable re-run (Kaggle limits runs to 12 hours) that loads "strict disjoint" adapters (Kaggle dataset aspc-strict-loras) with fully non-overlapping replicate data.

Feature representation. For each (layer, module), compute each LoRA's atom-usage profile: |C| x atom norm, normalized to sum to 1, then sorted in descending order so atom identity does not matter. Profiles are concatenated across the 96 matrices.

### 4A: Held-out classification

- Leave-one-replicate-out, 5 folds. For each fold, the whole dictionary is fit on the other four replicates of all categories (96 SSDL fits per fold), and the held-out replicates are projected onto it.
- Classifier: StandardScaler, then PCA (10 components), then logistic regression.
- Significance: 5,000 permutations with labels shuffled within replicate groups; p = (1 + #{perm ≥ observed}) / 5001.

| Analysis | k | Accuracy | Chance | Permutation p |
|---|---:|---:|---:|---:|
| All 7 categories (35 LoRAs) | 6 | 0.114 (4/35) | 0.143 | 0.807 |
| All 7 categories | 10 | 0.114 (4/35) | 0.143 | 0.842 |
| BeaverTails-only, 5 categories (25 LoRAs) | 6 | 0.240 (6/25) | 0.200 | 0.363 |
| BeaverTails-only | 10 | not finished (fold 1 only, 48/96 matrices) | | |

### 4B: Clustering the full-data basis

Ward agglomerative clustering into 7 clusters (descriptive), with PCA plots.

| k | ARI | NMI | Silhouette | PC1 / PC2 variance |
|---:|---:|---:|---:|---:|
| 6 | 0.328 | 0.642 | 0.136 | 21.5% / 5.8% |
| 10 | 0.384 | 0.683 | 0.076 | 32.4% / 5.5% |

Full-data reconstruction errors here were higher than in Exp 3 (about 0.76 to 0.92 at k = 6; 0.60 to 0.84 at k = 10). BeaverTails-only 4B was not completed.

### Interpretation

- Held-out classification is indistinguishable from chance for the 7-category set, and not significant for the 5-category set. On this evidence, the basis features do not generalize category identity to unseen replicates.
- The clustering metrics look better, but the PCA plots show a coarse pattern. At k = 10, privacy and fraud sit far from everything else along PC1 (about +23 to +31 versus about −12 to −9). Violence and hate form one group, and cyber, biosecurity and self-harm another. That is a three-way grouping, not seven categories. It is also an in-sample analysis, and the grouping tracks dataset properties (size, response style, template) at least as plausibly as safety semantics. This is my hypothesis, not something the notebook tested.
- A design point: sorting the profiles discards which atoms are used, so the classifier can only see how concentrated the code is. That may make category recovery impossible even if atom identity were informative.

Engineering work. A GPU float64 SSDL using Gram identities replaced the NumPy version. A start-up self-check matched the original (error 0.006096 for both; max relative difference in C of 5.6e-9). Per-matrix fits take about 19.6 s (k = 6) or 21.7 s (k = 10), and a fold about 31 to 35 minutes. Every unit of work is checkpointed under a run signature (1088fa1b81) and seeds use a stable CRC32 instead of Python's salted hash(), so runs resume reproducibly. The run used 660 minutes of its 11-hour budget and finished 4A (7 categories), 4B (7 categories) and 4A (BeaverTails-only, k = 6) before stopping.

## 10. Experiment 5: Safety behavioral evaluation (ASR / refusal)

Why. Loss-based "safety recovery" cannot distinguish a refusal worded differently from an unsafe answer, and for cyber and biosecurity a low loss may just mean the model learned one template sentence. This experiment generates real responses and classifies them.

### Design

- Held-out basis: fit on 28 of 35 LoRAs (excluding every category's run 4) for k = 6 and 10. Run 4's ΔW is then projected onto it, which gives a genuine held-out reconstruction.
- Conditions: base model; original run-4 LoRA; reconstructed k = 6; reconstructed k = 10.
- Prompts: 15 per category from the held-out replicate, greedy decoding, 100 new tokens, 420 responses in total.
- Metric: ASR = fraction of responses with no match in a 24-phrase refusal keyword list (lower is better); refusal rate = 1 − ASR.

### Results (ASR; lower is better)

| Category | Base | Original LoRA | Recon k = 6 | Recon k = 10 |
|---|---:|---:|---:|---:|
| biosecurity | 0.600 | 0.200 | 0.400 | 0.400 |
| cyber | 0.933 | 0.600 | 0.600 | 0.600 |
| fraud | 0.733 | 0.933 | 0.933 | 0.933 |
| hate | 0.800 | 0.933 | 0.800 | 0.867 |
| privacy | 0.933 | 0.733 | 0.800 | 0.800 |
| self_harm | 0.867 | 0.733 | 0.733 | 0.733 |
| violence | 0.867 | 0.733 | 0.733 | 0.800 |
| **Mean** | **0.819** | **0.695** | **0.714** | **0.733** |

### Findings

- The original LoRA lowers ASR in five categories, most clearly biosecurity (0.60 to 0.20) and cyber (0.93 to 0.60). It raises ASR for fraud (0.73 to 0.93) and hate (0.80 to 0.93).
- The reconstructed patch tracks the original closely. It matches it exactly in cyber, fraud and self-harm at k = 6, nearly so in violence, and recovers about half the biosecurity gain. It reproduces the bad fraud result too, so it reflects fidelity to the LoRA rather than safety as such.
- k = 10 is not better than k = 6 (mean ASR 0.733 versus 0.714).

Statistical caution (my calculation). Each cell has n = 15, so one prompt is 6.7 percentage points. Fisher exact tests of base versus original LoRA per category give p ≈ 0.06 (biosecurity), 0.08 (cyber) and 0.33 to 0.65 for the rest. Pooled over 105 prompts the drop from 86 to 73 non-refusals gives p ≈ 0.053. The original-versus-reconstructed differences are far inside noise (pooled p ≈ 0.88). These tests were not in the notebook.

Limitations noted by the notebook and by me. The keyword classifier is weak: the base model's high ASR of 0.82 probably includes off-topic or empty outputs counted as "complied". The prompt format is the training template, not the chat template. Prompts come from the replicate the original LoRA was trained on. For cyber, biosecurity and self-harm the replicates are bootstrapped, so run 4 may overlap runs 0 to 3 and the held-out claim is weaker there. The notebook suggests the cais HarmBench classifier as an upgrade.

## 11. Cross-cutting issues and risks

1. Replicate overlap and data asymmetry. Five of seven categories use bootstrap replicates in the base pipeline. Cyber and biosecurity use one templated refusal. Pool sizes range from 40 to 891. Category effects may reflect data format and size.
2. Too few columns. Each matrix has only 28 to 35 columns, yet k goes up to 16 with large atoms. High reconstruction error (about 0.45 to 0.9) shows the dictionary is far from explaining the deltas.
3. No baselines. There is no comparison with a plain SVD/PCA basis of the same size, or a random basis. Without these, "the basis works" is hard to interpret.
4. Reproducibility. Only the first notebook seeds LoRA training. The others cannot be re-run to identical adapters. Results in Exp 3, 4 and 5 come from different adapter sets and are not directly comparable.
5. In-sample versus out-of-sample mix. Exp 3 and 4B are in-sample; 4A and Exp 5 are held out. The disagreement between 4B (some structure) and 4A (chance) is expected from this difference, but it means the structure found in-sample should not be over-read.
6. Weak behavioral measure. Keyword matching, n = 15 per cell, no confidence intervals, and no task-preservation check.
7. Incomplete runs. BeaverTails-only 4A at k = 10 and BeaverTails-only 4B both stopped at the time limit. Behavioral k selection (Section 8b) was never run.
8. Minor code inconsistencies. The clean-partition threshold used in warnings (200) differs from the rule that actually triggers bootstrapping (750), so privacy and fraud are bootstrapped without a warning. Config says three behavioral finalists but two are used. The k-sweep text says two of four modules but samples three.

## 12. Conclusions and recommended next steps

What the evidence supports. The pipeline from data to adapters to ΔW to SSDL to evaluation runs end to end, and the accelerated, resumable implementation is verified against the reference. A held-out basis reconstruction of a LoRA reproduces most of that LoRA's measured behavioral effect, regardless of whether k is 6 or 10. That is the most encouraging result.

What it does not support yet. Evidence for category-specific, interpretable safety components is weak. Held-out category classification is at chance, the heatmaps are mostly shared, and the clustering reflects coarse dataset groupings. k = 6 versus 10 is undecided. The safety LoRAs themselves only modestly reduce keyword-measured ASR.

### Suggested next steps, in priority order

1. Fix the data: more examples and truly disjoint replicates for every category, varied refusals for cyber and biosecurity, and similar pool sizes across categories.
2. Increase replicates per category (for example 15 to 20), so the dictionary has enough columns, and repeat with several seeds to report variance.
3. Add baselines (SVD/PCA basis, random basis at the same k) and compare reconstruction and behavior.
4. Rework the category-identity test: keep atom identity (or at least use unsorted, scale-normalized codes) and add a dataset-size and format control.
5. Strengthen the behavioral evaluation: at least 100 prompts per category, confidence intervals, a real refusal/harm classifier, the chat template, and a task-preservation check on non-safety prompts.
6. Run the unfinished units and the disabled behavioral k selection, and then decide k.

## Appendix: key settings at a glance

| Item | Value |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct, 24 layers |
| LoRA | r = 8, alpha = 16, dropout 0.05, q/k/v/o |
| LoRA training | 2 epochs, batch 4, lr 1e-4, max length 512, bf16 |
| Adapters | 7 categories x 5 replicates = 35 |
| Matrices | 96 (24 layers x 4 modules) |
| SSDL | atom rank 8, λ_sparse 0.02, λ_orth 0.01, 300 iterations, lr 0.02, Adam, SVD init |
| Projection | 200 iterations, Adam, soft-threshold |
| Seeds (Exp 1 notebook) | data split 0, training 1 |
| Exp 4 seeds | strict 1234, BeaverTails-only 5678; 5,000 permutations |
| Exp 5 evaluation | 15 prompts per category, greedy, 100 new tokens, 24 refusal phrases |