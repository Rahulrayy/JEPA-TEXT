# Text-JEPA: Joint Embedding Predictive Architecture for Language

> Porting the JEPA self-supervised learning objective from vision to text, and studying what happens to representation geometry when you train a language model to predict masked representations instead of masked tokens.

---

## Table of Contents

- [Overview](#overview)
- [Background and Motivation](#background-and-motivation)
- [Architecture](#architecture)
- [Masking Strategy](#masking-strategy)
- [Training Details](#training-details)
- [Training Curve](#training-curve)
- [Evaluation](#evaluation)
  - [Linear Probe on SST-2](#1-linear-probe-on-sst-2)
  - [Sentence Similarity on STS-B](#2-sentence-similarity-probe-on-sts-b)
  - [Embedding Geometry Analysis](#3-embedding-geometry-analysis)
- [Figures](#figures)
- [Key Findings](#key-findings)
- [Limitations and Future Work](#limitations-and-future-work)
- [Project Structure](#project-structure)
- [Setup and Usage](#setup-and-usage)
- [References](#references)

---

## Overview

This project implements Text-JEPA, a text adaptation of the Joint Embedding Predictive Architecture originally proposed for image self-supervised learning (I-JEPA, Assran et al. 2023). The core idea is to replace token-level masked language modelling with representation-level prediction. Rather than training a model to predict which token fills a masked position, Text-JEPA trains a model to predict the continuous embedding vector that a target encoder would assign to the masked span. The model never decodes back to discrete tokens. Everything happens in representation space.

The model is built on top of `distilbert-base-uncased` as an initialisation, trained on WikiText-103 for 5000 optimizer steps, and evaluated on three axes: downstream classification performance via linear probing on SST-2, semantic similarity alignment via STS-B, and embedding space geometry via isotropy and pairwise cosine similarity analysis.

The primary finding is that the JEPA objective substantially improves the geometric quality of the embedding space, reducing average pairwise cosine similarity from 0.93 to 0.60 over the course of training, while simultaneously reducing performance on downstream tasks relative to the distilbert initialisation baseline. This reveals a tradeoff between geometric isotropy and semantic task utility that is worth studying further.

---

## Background and Motivation

### The problem with token-level prediction

Standard masked language modelling (BERT, RoBERTa) trains a model to predict the exact token that was masked. This works well in practice but has a conceptual inefficiency: the model must commit to a specific surface form even when many alternatives would be semantically equivalent. For example, given "The cat sat on the [MASK]", predicting "mat", "floor", "rug", and "ground" are all correct, but the model is penalised for any answer other than the one that was originally there. The training signal is noisy because it conflates semantic prediction with lexical selection.

### What JEPA does differently

I-JEPA (Assran et al. 2023) showed in the vision domain that predicting representations rather than pixels produces better semantic embeddings. Instead of reconstructing the exact pixel values of a masked patch, the model predicts the representation that a target encoder would assign to that region. The key insight is that representations abstract away low-level surface details. Two patches that look visually different but depict the same concept will have similar representations, so the model is rewarded for getting the concept right rather than the exact appearance.

The same logic should apply to language. If the model predicts the representation of "mat" but the ground truth was "floor", the representations of those two words are much closer to each other in embedding space than their token indices would suggest. The JEPA objective therefore rewards semantic understanding more directly than cross-entropy over vocabulary logits.

### The anisotropy problem in BERT

A separate motivation comes from a well-documented problem with contextual word embeddings: anisotropy. Ethayarajh (2019) showed that BERT-family models produce embedding spaces where all representations cluster in a narrow cone. Randomly sampled sentence pairs have cosine similarities around 0.9, far from the expected 0 for a well-distributed space. This is problematic because cosine similarity is the standard way to compare sentence embeddings, but if all embeddings point in roughly the same direction, cosine similarity becomes an unreliable measure of semantic proximity.

The Text-JEPA cosine loss directly optimises the angle between predicted and target representations. Over training, this should push the model to use a wider range of directions in representation space, reducing the anisotropy inherited from the BERT pretraining objective.

---

## Architecture

```
                     Context Encoder (trainable)
                     initialised from distilbert-base-uncased
                              |
  [The cat sat on [MASK] quietly]  -->  [emb_1, emb_2, ..., emb_n]
                                                   |
                                               Predictor
                                    (3-layer transformer, 384 hidden dim)
                                               |
                                               v
                                    [pred_emb_at_masked_positions]
                                               |
                                   cosine loss in representation space
                                               |
  [The cat sat on the mat quietly]  -->  Target Encoder  -->  [tgt_emb_at_masked_positions]
                                          (EMA copy, no grad)
```

### Context Encoder

A 6-layer transformer encoder initialised from `distilbert-base-uncased` (66M parameters). The encoder receives the masked input sequence, where masked token positions have been replaced with the `[MASK]` token id. It produces a sequence of hidden states of dimension 768, one per input token. During training, the context encoder receives gradients and its weights are updated by the optimizer.

### Target Encoder

An exponential moving average (EMA) copy of the context encoder. The target encoder receives the original unmasked input sequence and produces the representations that the predictor is trained to match. It never receives gradients directly. Its weights are updated only through the EMA rule after each optimizer step:

```
target_weights = decay * target_weights + (1 - decay) * context_weights
```

The EMA stabilises training by ensuring that the prediction target changes slowly. Without it, the context encoder and predictor can find a trivial solution where both networks collapse to producing the same constant representation for every input. This collapse is the primary failure mode for joint embedding methods, and the EMA is the main safeguard against it. The same mechanism is used in BYOL, DINO, and the original I-JEPA.

The EMA decay is ramped linearly from 0.996 to 1.0 over the course of training. At decay = 1.0, the target encoder receives no further updates from the context encoder and its weights become fixed. This is intentional and follows the same schedule used in DINO: late in training the target provides a completely stable reference, which encourages the context encoder to refine its representations rather than chasing a moving target. The practical effect is that the target encoder is essentially frozen for the last few hundred steps of the 5000-step run. This behaviour may contribute to the loss plateau observed after step 4000 and is discussed further in the training curve section.

### Predictor

A shallow 3-layer transformer with 768-dimensional input (to match the context encoder output), a 384-dimensional internal representation, and 768-dimensional output (to match the target encoder output). The predictor is intentionally kept narrower than the encoder. This design choice is important: a predictor that is too powerful can learn to copy the encoder output directly, bypassing the need to develop predictive representations. By making the predictor a bottleneck, the architecture forces the context encoder to produce informative representations that the predictor can then reason about.

### Loss Function

Cosine loss between predicted and target representations at masked token positions:

```python
pred_n  = F.normalize(pred, dim=-1)   # unit normalise along embedding dim
tgt_n   = F.normalize(target, dim=-1)
loss    = 2 - 2 * (pred_n * tgt_n).sum(dim=-1).mean()
```

Here `pred_n * tgt_n` is element-wise multiplication followed by `.sum(dim=-1)`, which computes the dot product between each normalised predicted and target vector pair. This equals the cosine similarity since both vectors are unit normalised. The loss is 0 when predicted and target vectors are identical and 4 when they are exactly opposite. It is equivalent to mean squared error on the unit hypersphere.

---

## Masking Strategy

Contiguous span masking is used rather than random independent token masking. At each training step, 4 spans are sampled per sequence. Span lengths are drawn from a normal distribution with mean 5 and standard deviation 2, clipped to the range [1, 15]. Span start positions are sampled uniformly within the real (non-padding) token range of the sequence.

The config specifies a target `mask_ratio` of 0.4, which acts as an upper bound on how many tokens can be masked per sequence rather than a guaranteed proportion. The actual masking ratio for a given sequence depends on the sampled span lengths and the real sequence length. With 4 spans of mean length 5, approximately 20 tokens are masked per sequence on average. WikiText-103 sentences vary considerably in length after tokenisation, so the effective masking ratio varies across examples and is not precisely 40% on average. The 0.4 figure in the config is a soft ceiling, not a measured outcome.

Span masking is a deliberate design choice. Single-token masking as in BERT can often be resolved by local context, for example inferring "the [MASK] barked" from surrounding words. Span masking forces the model to predict a larger contiguous region, which requires understanding broader context and meaning. This is a closer analogue to I-JEPA's approach of masking spatial patches in images, where each masked region corresponds to a meaningful area of the image rather than isolated pixels.

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Base model | distilbert-base-uncased |
| Encoder hidden dim | 768 |
| Encoder layers | 6 |
| Predictor hidden dim | 384 |
| Predictor layers | 3 |
| Predictor attention heads | 6 |
| Physical batch size | 64 |
| Gradient accumulation steps | 4 |
| Effective batch size | 256 |
| Learning rate | 1.5e-4 |
| LR schedule | cosine decay with linear warmup |
| Warmup steps | 1000 |
| Total optimizer steps | 5000 |
| EMA decay start | 0.996 |
| EMA decay end | 1.0 |
| EMA decay schedule | linear ramp over total steps |
| Max sequence length | 256 tokens |
| Masking spans per sequence | 4 |
| Mean span length | 5 tokens |
| Span length std | 2 tokens |
| Loss function | cosine loss in representation space |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Gradient clipping | max norm 1.0 |
| Tokenizer | distilbert-base-uncased (WordPiece) |

**Training corpus.** WikiText-103, a dataset of 103 million tokens of clean Wikipedia text. Empty lines and section headers (lines starting with " =") were filtered out, leaving approximately 787,599 training sequences after tokenisation.

**Hardware.** Two NVIDIA Tesla T4 GPUs (15GB VRAM each) on Kaggle, using PyTorch `DataParallel`. Gradient accumulation was used to achieve an effective batch size of 256 while keeping the per-GPU memory footprint at approximately 5GB per device. The EMA update and checkpoint saving always operate on the underlying raw model accessed via `model.module`, not the DataParallel wrapper.

**Gradient accumulation.** With a physical batch size of 64 and accumulation steps of 4, each optimizer step processes 256 samples in total across 4 forward passes. The loss is divided by the accumulation count before calling `.backward()` so that gradients average correctly across micro-batches rather than summing.

---

## Training Curve

The training loss follows a pattern consistent with stable JEPA learning. The loss is the cosine loss described above, averaged across all masked token positions in the batch. The model is initialised from the pretrained `distilbert-base-uncased` weights for the context encoder, plus a randomly initialised predictor. The loss at step 1 therefore reflects a pretrained encoder being asked to generate predictions through an untrained predictor, not a randomly initialised system.

| Step | Loss | Notes |
|---|---|---|
| 1 | 2.03 | pretrained distilbert encoder, randomly initialised predictor |
| 10 | 2.01 | lr near zero, warmup just started |
| 50 | 1.46 | warmup phase, rapid early drop |
| 100 | 1.04 | loss dropping quickly as lr climbs |
| 200 | 0.77 | |
| 300 | 0.62 | lr near peak |
| 500 | 0.34 | |
| 700 | 0.20 | |
| 1000 | 0.16 | lr reached peak, warmup complete |
| 1200 | 0.16 | plateau as cosine decay begins |
| 2000 | 0.19 | loss rising as lr drops and EMA decay increases |
| 3000 | 0.24 | |
| 4000 | 0.27 | cosine decay bringing lr near minimum |
| 5000 | 0.29 | training complete |

The rise in loss after step 1000 has three plausible contributing factors. First, the learning rate begins its cosine decay from the peak value, so weight updates become smaller. Second, the EMA decay coefficient ramps from 0.996 toward 1.0, making the target encoder change more slowly and eventually freeze entirely, which makes the prediction target harder to match precisely because the context encoder keeps updating while the target does not. Third, since no validation loss was tracked, overfitting on the WikiText-103 training set cannot be fully ruled out, though it is considered unlikely given that 5000 optimizer steps on a 103M token corpus is a very short run relative to standard pretraining schedules.

---

## Evaluation

Three evaluation protocols were run at two checkpoints from the full training run (step 2000 and step 4000). These are compared against the raw `distilbert-base-uncased` model evaluated without any JEPA training, which serves as the clean baseline. A separate debug-run result at step 500 (small config, batch size 8, sequence length 128) is also included for reference but should not be treated as equivalent to the full-config results since the debug config differs in sequence length and batch size.

Note on pooling strategy: SST-2 linear probing uses the CLS token embedding, following the standard practice for classification with BERT-family models where the CLS token is specifically trained for sequence-level tasks. STS-B and geometry analysis use mean pooling over all real (non-padding) token positions, which is standard practice for sentence similarity tasks. These are different aggregation strategies. After JEPA training the CLS token receives no special training signal since the JEPA objective operates on all masked positions equally, so the choice of CLS versus mean pooling may affect results differently for the JEPA-trained model than for the original distilbert baseline. This inconsistency is noted as a limitation.

---

### 1. Linear Probe on SST-2

**Protocol.** The context encoder is frozen. A single linear layer is trained on top of the CLS token embedding to classify binary sentiment (positive/negative) on the Stanford Sentiment Treebank (SST-2). The linear head is trained for 10 epochs with the Adam optimizer at learning rate 1e-3 and batch size 64. Accuracy is reported on the official SST-2 validation set (872 examples).

This protocol is the standard way to evaluate unsupervised representation quality. A linear model can only perform well if the encoder's representations are already linearly separable with respect to the task. If the encoder learns general-purpose semantic structure, a linear layer should be able to exploit it without any fine-tuning of the encoder itself.

| Checkpoint | SST-2 Validation Accuracy |
|---|---|
| Raw distilbert-base-uncased (no JEPA training) | ~81% |
| Step 2000 | 73.74% |
| Step 4000 | 75.00% |

The raw distilbert baseline figure of approximately 81% is consistent with published results for distilbert-base-uncased evaluated with a frozen encoder and a linear classification head on SST-2. SST-2 accuracy drops to 73-75% after Text-JEPA training. For context, a fully fine-tuned distilbert-base on SST-2 achieves around 91%, so the 81% baseline already reflects a significant gap from fine-tuned performance, and Text-JEPA widens that gap further.

---

### 2. Sentence Similarity Probe on STS-B

**Protocol.** The context encoder is frozen. Sentence embeddings are computed by mean pooling the token representations over the real (non-padding) token positions. The Pearson and Spearman correlation between the cosine similarity of sentence embedding pairs and human-annotated similarity scores (0 to 5 scale) from the STS-B test set (1,379 pairs) is reported.

STS-B tests whether the geometric structure of the embedding space aligns with human semantic judgements. A model whose embeddings reflect sentence meaning should produce higher cosine similarity for pairs that humans rate as highly similar, and lower cosine similarity for pairs rated as dissimilar.

| Checkpoint | Pearson r | Spearman r |
|---|---|---|
| Raw distilbert-base-uncased (no JEPA training) | ~0.48 | ~0.50 |
| Step 2000 | 0.1602 | 0.2084 |
| Step 4000 | 0.1598 | 0.2205 |

The raw distilbert baseline of approximately 0.48 Pearson is consistent with published figures for distilbert without fine-tuning on STS-B. SimCSE-BERT, a model explicitly trained for sentence similarity, achieves around 0.80 Pearson. Text-JEPA moves in the opposite direction, ending up substantially below even the raw distilbert baseline.

---

### 3. Embedding Geometry Analysis

**Protocol.** 1,715 sentences from the WikiText-103 validation split are encoded using mean pooling over real token positions. Three geometry metrics are computed.

**Isotropy score** is the ratio of the minimum to maximum singular value of the centred embedding matrix, computed via SVD. A value near 1.0 indicates the space is perfectly isotropic. A value near 0 indicates high anisotropy. In practice this metric is extremely sensitive: a single dominant singular value drives the ratio to near zero even when the remaining dimensions are reasonably distributed. As a result it registers as effectively zero for all checkpoints and cannot differentiate between them. It is retained here for completeness but the average cosine similarity is the more informative measure of anisotropy in this setting. The singular value spectra plots provide richer information about the structure of the space than the scalar isotropy ratio does.

**Average pairwise cosine similarity** is the mean cosine similarity over 10,000 randomly sampled embedding pairs. A value near 0 is ideal. Values above 0.5 indicate the space is collapsed into a cone where all embeddings point in roughly the same direction.

**Effective rank** is the number of dimensions needed to explain 90% of the total variance, computed from the singular value decomposition of the embedding matrix.

| Checkpoint | Isotropy Score | Avg Cosine Sim | Effective Rank (90% var) |
|---|---|---|---|
| Raw distilbert-base-uncased | ~0.0 | 0.9286 | 424 / 768 dims |
| Step 2000 | ~0.0 | 0.8179 | 381 / 768 dims |
| Step 4000 | ~0.0 | 0.5967 | 388 / 768 dims |

The raw distilbert geometry figures were obtained from the debug-run checkpoint at step 500 (500 very small-batch steps, effectively reflecting the initial pretrained weights since the learning rate was near zero for most of those steps). These are treated as a proxy for the raw distilbert baseline geometry, though a direct evaluation of the unmodified distilbert checkpoint would be cleaner.

---

## Figures

### Pairwise Cosine Similarity Histograms

These histograms show the distribution of cosine similarities between 5,000 randomly sampled sentence embedding pairs. Each histogram is a snapshot of the embedding space geometry at a given checkpoint. A distribution centred near 0 would indicate a healthy, isotropic space. The rightward clustering near 0.95 in the baseline is the BERT anisotropy problem.

**Raw distilbert baseline (step 500 debug, effectively untrained JEPA):**
![cosine histogram step 500](images/cosine_hist_step_500.png)

**Step 2000:**
![cosine histogram step 2000](images/cosine_hist_step_2000.png)

**Step 4000:**
![cosine histogram step 4000](images/cosine_hist_step_4000.png)

The leftward shift of the distribution is clearly visible across the three checkpoints. At the baseline, almost all cosine similarities are between 0.85 and 1.0, with a sharp peak near 0.95. By step 4000, the distribution has spread considerably and the peak has moved left. Average cosine similarity drops from 0.93 to 0.60, a reduction of 0.33 over 4000 training steps.

### Singular Value Spectra

These plots show the top 64 singular values of the centred embedding matrix at each checkpoint. A steep drop after the first few singular values means nearly all variance is carried by a small number of directions. A flatter curve would indicate a more uniform, higher-rank space.

**Raw distilbert baseline (step 500 debug):**
![singular value spectrum step 500](images/sv_spectrum_step_500.png)

**Step 2000:**
![singular value spectrum step 2000](images/sv_spectrum_step_2000.png)

**Step 4000:**
![singular value spectrum step 4000](images/sv_spectrum_step_4000.png)

The steep initial drop visible at the baseline persists at step 4000, which explains why the scalar isotropy ratio remains near zero despite the improvement in average cosine similarity. The top singular values remain dominant even as the overall pairwise geometry spreads out. These are measuring related but distinct properties of the space.

---

## Key Findings

### Finding 1: Text-JEPA substantially reduces embedding anisotropy

The most consistent and robust result across all checkpoints is the reduction in average pairwise cosine similarity. Starting from a distilbert initialisation with average cosine similarity of 0.93, training with the JEPA cosine loss brought this down to 0.82 by step 2000 and 0.60 by step 4000. This is a drop of 0.33 absolute over 4000 steps.

This result is mechanistically expected. The cosine loss directly penalises the angle between predicted and target vectors. The gradient updates push the encoder to produce representations that are more spread out and directionally diverse, so that the predictor can distinguish between different semantic regions of the space and produce accurate directional predictions. The anisotropy reduction is a geometric consequence of the training objective working as intended.

What is notable is the magnitude and consistency of the change. A drop from 0.93 to 0.60 in average cosine similarity in only 5000 steps represents a meaningful structural change in the embedding space. The cosine histograms show this visually: at the baseline, almost every sentence pair has cosine similarity above 0.85 with a sharp peak near 0.95. By step 4000, the distribution has broadened and shifted left substantially.

The improvement is also monotonic across the two full-run checkpoints (0.82 at step 2000, 0.60 at step 4000), indicating a stable and cumulative effect rather than noise.

### Finding 2: Downstream task performance degrades relative to the distilbert initialisation

SST-2 linear probe accuracy dropped from approximately 81% (raw distilbert) to 73.74% at step 2000 and 75.00% at step 4000. STS-B Pearson correlation dropped from approximately 0.48 to 0.16.

These results go in the opposite direction from Finding 1. While the geometric quality of the embedding space improves by the anisotropy measure, the utility of the space for downstream tasks decreases. This is not a contradiction but it is a meaningful and informative tension.

The distilbert initialisation encodes a great deal of semantic structure accumulated over masked language modelling pretraining on a large corpus. This structure is reflected in the 81% SST-2 baseline: a single linear layer can exploit the encoder's representations to classify sentiment at that accuracy without any encoder fine-tuning. The JEPA objective does not preserve this structure. As training progresses, the encoder's representations are reorganised according to the cosine loss, which rewards geometric spread but does not reward alignment with sentiment labels or human similarity judgements.

### Finding 3: The JEPA cosine loss and semantic task alignment are not the same thing

The STS-B result is the sharpest illustration of the tradeoff. STS-B directly measures whether cosine similarity is a useful signal for semantic proximity. One might expect that a model trained with a cosine loss in representation space would produce embeddings where cosine similarity is more semantically meaningful, because the model has been trained to make fine-grained angular distinctions. The results show the opposite: Pearson drops from 0.48 to 0.16.

The reason is that the JEPA cosine loss is a local, instance-level objective. For each training example it optimises the angle between the predictor's output and the target encoder's representation at the masked positions of that specific sequence. It does not optimise the global structure of the embedding space with respect to semantic similarity across different sentences. The distilbert baseline inherits semantic structure from MLM pretraining, where semantically related words share vocabulary-level prediction patterns. The JEPA objective replaces this with a prediction objective about contextual completeness rather than lexical semantics, and the global semantic structure of the space degrades as a result.

### Finding 4: SST-2 partially recovers between step 2000 and step 4000

SST-2 accuracy drops from 81% to 73.74% at step 2000, then partially recovers to 75.00% at step 4000. This is a small improvement (1.26 percentage points) over a period where the geometry continues to improve substantially (avg cosine sim drops from 0.82 to 0.60).

This partial recovery suggests the encoder does not simply deteriorate monotonically. There may be a phase where the model begins to re-learn semantic structure under the JEPA objective after the initial disruption of the distilbert representations. Whether this recovery would continue and eventually surpass the baseline given much more training is an open question that this experiment cannot answer.

STS-B, by contrast, stays essentially flat at 0.16 between step 2000 and step 4000, suggesting that the partial SST-2 recovery is not driven by a general improvement in semantic structure but possibly by something more specific to the classification task.

### Finding 5: The geometry improvement and task degradation are partially decoupled

The monotonic improvement in average cosine similarity does not correlate with further degradation in SST-2 performance between step 2000 and step 4000. This decoupling indicates that geometric isotropy and semantic task utility are not the same property and do not necessarily move together.

A model can become more geometrically isotropic without becoming more semantically useful for downstream tasks. Equally, the fact that SST-2 partially recovers while geometry continues to improve suggests the two axes of quality can move in opposite directions simultaneously. This is a meaningful finding for the broader question of what the JEPA objective actually optimises for and how it relates to other notions of representation quality.

### Finding 6: 5000 steps is insufficient to observe full JEPA learning dynamics

The training run starts from pretrained distilbert weights rather than random initialisation. This creates a particular learning dynamic: the model starts with good representations and the JEPA objective then modifies them. In the early phase of training the optimizer makes large changes to the encoder weights to accommodate the new objective, which may temporarily disrupt the semantic structure inherited from pretraining.

Standard BERT pretraining runs for hundreds of thousands to millions of steps. A 5000-step run is in a transition phase. The loss curve shows convergence to a local region, but that region may not be representative of where the model would end up after full-scale JEPA pretraining over a much longer schedule. The partial SST-2 recovery between step 2000 and step 4000 is consistent with the model still being in transition.

---

## Limitations and Future Work

**Short training run.** 5000 optimizer steps is far shorter than standard pretraining schedules. The task performance degradation may partly reflect an incomplete transition where distilbert-inherited representations have been disrupted but JEPA-structured representations have not yet fully formed.

**No clean distilbert baseline for geometry.** The geometry baseline figures (avg cosine sim 0.93, effective rank 424) were obtained from a debug-run checkpoint at step 500 with a small batch size and short sequence length, which is a proxy for the raw distilbert checkpoint rather than a direct evaluation. A cleaner baseline would evaluate the unmodified distilbert-base-uncased model directly.

**Isotropy score is uninformative.** The min/max singular value ratio registers as effectively zero for all checkpoints and cannot differentiate between them. It is retained for completeness but average cosine similarity is the more reliable and interpretable indicator of anisotropy in this setting. A better scalar isotropy measure such as the partition function estimator from Mu and Viswanath (2018) would be worth using in future work.

**Inconsistent pooling strategy across evaluations.** SST-2 linear probing uses the CLS token embedding, while STS-B and geometry analysis use mean pooling. These are different representations and may respond differently to JEPA training since the JEPA objective applies equally to all masked positions without special treatment of the CLS token. Future work should either unify the pooling strategy or evaluate both approaches systematically.

**No validation loss tracking.** Only training loss was monitored. Without a held-out validation loss curve it is not possible to rule out overfitting as a contributing factor to the loss rise after step 1000, though it is unlikely to be the dominant cause given the short training run relative to the corpus size.

**EMA decay reaching 1.0.** At decay = 1.0 the target encoder receives no further updates and its weights are frozen. This happens progressively through the second half of training as the decay ramps toward 1.0. The practical consequence is that the target encoder is essentially fixed for the final few hundred steps. This is intentional and follows DINO's schedule, but it means the training dynamics in the final phase are qualitatively different from the earlier phase and may contribute to the loss plateau above step 4000.

**No ablations.** The effect of masking strategy (span vs random), EMA decay rate, predictor width, and loss function (cosine vs MSE) were not studied due to compute constraints.

**Initialised from distilbert rather than trained from scratch.** Starting from a pretrained checkpoint makes it difficult to attribute the final representations to either pretraining or the JEPA objective. A cleaner experiment would train from scratch with the JEPA objective over a full pretraining schedule.

**Potential future directions** include training from random initialisation over a longer schedule, ablating the masking strategy and EMA schedule, comparing Text-JEPA geometry against SimCSE and other contrastive sentence embedding methods, unifying the pooling strategy across all evaluations, and tracking validation loss throughout training.

---

## Project Structure

```
project7_text_jepa/
│
├── README.md
│
├── images/                       # all figures referenced in this readme
│   ├── cosine_hist_step_500.png
│   ├── cosine_hist_step_2000.png
│   ├── cosine_hist_step_4000.png
│   ├── sv_spectrum_step_500.png
│   ├── sv_spectrum_step_2000.png
│   └── sv_spectrum_step_4000.png
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tokenizer.py          # HuggingFace tokenizer wrapper
│   │   ├── masking.py            # span masking strategy
│   │   └── dataset.py            # WikiText-103 PyTorch dataset and dataloader
│   │
│   ├── model/
│   │   ├── __init__.py
│   │   ├── context_encoder.py    # DistilBERT encoder wrapper
│   │   ├── target_encoder.py     # EMA wrapper around context encoder
│   │   ├── predictor.py          # shallow transformer predictor head
│   │   └── text_jepa.py          # full model wiring
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py              # main training loop with gradient accumulation and DataParallel
│   │   ├── loss.py               # cosine and MSE loss implementations
│   │   ├── ema.py                # EMA decay schedule
│   │   └── scheduler.py          # cosine LR schedule with linear warmup
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── linear_probe.py       # frozen encoder linear probe on SST-2 and MNLI
│       ├── retrieval_probe.py    # STS-B Pearson and Spearman correlation
│       └── embedding_geometry.py # isotropy score, avg cosine sim, singular value plots
│
├── configs/
│   ├── small_debug.yaml          # quick sanity check: 500 steps, small model
│   └── base_wikitext.yaml        # main training configuration
│
├── checkpoints/                  # saved during training
│
└── outputs/
    ├── eval_results/             # JSON files with linear probe and STS-B scores
    └── geometry/                 # JSON files and plots from geometry analysis
```

---

## Setup and Usage

### Prerequisites

Python 3.10 or later. CUDA 12.1 recommended for GPU training. CPU training is possible with the small debug config.

### Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac

pip install -r requirements.txt
```

### Sanity check

```bash
python -m src.training.train \
    --config configs/small_debug.yaml \
    --log_every 50
```

Expected: loss should drop from around 2.0 to around 0.5 within 500 steps. The first run will download distilbert weights (~250MB) and WikiText-103 (~500MB) automatically.

### Full training

```bash
python -m src.training.train \
    --config configs/base_wikitext.yaml \
    --output_dir checkpoints/base_run_001 \
    --log_every 200 \
    --max_steps 10000
```

All scripts must be run as modules from the project root directory using `python -m` so that the `src.*` import paths resolve correctly.

### Evaluation

```bash
# embedding geometry analysis and plots
python -m src.evaluation.embedding_geometry \
    --checkpoint checkpoints/base_run_001/step_4000.pth \
    --output_dir outputs/geometry

# STS-B sentence similarity correlation
python -m src.evaluation.retrieval_probe \
    --checkpoint checkpoints/base_run_001/step_4000.pth \
    --output_dir outputs/eval_results

# SST-2 linear probe
python -m src.evaluation.linear_probe \
    --checkpoint checkpoints/base_run_001/step_4000.pth \
    --task sst2 \
    --output_dir outputs/eval_results

# both SST-2 and MNLI
python -m src.evaluation.linear_probe \
    --checkpoint checkpoints/base_run_001/step_4000.pth \
    --task both \
    --output_dir outputs/eval_results
```

Omit `--checkpoint` to evaluate the raw distilbert initialisation as a baseline.

---

## References

- Assran et al. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *CVPR 2023*. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL 2019*. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Grill et al. (2020). Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning. *NeurIPS 2020*. [arXiv:2006.07733](https://arxiv.org/abs/2006.07733)
- Caron et al. (2021). Emerging Properties in Self-Supervised Vision Transformers. *ICCV 2021*. [arXiv:2104.14294](https://arxiv.org/abs/2104.14294)
- Ethayarajh (2019). How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings. *EMNLP 2019*. [arXiv:1909.00512](https://arxiv.org/abs/1909.00512)
- Gao et al. (2021). SimCSE: Simple Contrastive Learning of Sentence Embeddings. *EMNLP 2021*. [arXiv:2104.08821](https://arxiv.org/abs/2104.08821)
- Mu and Viswanath (2018). All-but-the-Top: Simple and Effective Postprocessing for Word Representations. *ICLR 2018*. [arXiv:1702.01417](https://arxiv.org/abs/1702.01417)
- LeCun (2022). A Path Towards Autonomous Machine Intelligence. [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf)
- Merity et al. (2016). Pointer Sentinel Mixture Models. WikiText-103 dataset. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
- Wang et al. (2018). GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. *ICLR 2019*. [arXiv:1804.07461](https://arxiv.org/abs/1804.07461)