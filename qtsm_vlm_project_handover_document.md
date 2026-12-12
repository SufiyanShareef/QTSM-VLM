# Project Handover Document: QTSM-VLM

**Target Recipient:** AI Coding & Research Assistant (Antigravity / Local IDE Agent)  
**Project Title:** QTSM-VLM: Query-Guided Visual Token Pruning for Low-Latency Edge Vision-Language Models  
**Current Status:** Literature Review, Research Gap, and Mathematical Methodology Completed. Ready for Section 4 (Experimental Setup), PyTorch Implementation, and Edge Benchmarking.  

---

## 1. Executive Summary & Core Objective

### Problem Statement
Lightweight Vision-Language Models (VLMs) deployed on resource-constrained edge hardware (e.g., 4 GB VRAM GPUs, embedded NPUs) suffer from severe latency and memory bottlenecks during the transformer decoder prefill phase. High-resolution vision encoders generate dense sequences of visual tokens ($N_v$), causing self-attention complexity ($\mathcal{O}(N^2)$) and Key-Value (KV) cache consumption to spike, inflating Time-To-First-Token (TTFT).

### Proposed Solution: QTSM-VLM
**QTSM-VLM** is a lightweight, plug-and-play visual token pruning module positioned at the interface between the vision projection layer and the language model decoder (or within the earliest decoder layer). Using text-query embeddings to compute cross-modal saliency scores, QTSM-VLM dynamically retains the top-$k$ most task-relevant visual tokens and prunes redundant background patches *before* deep transformer prefill occurs.

---

## 2. Completed Research & Theoretical Foundation

### A. Literature Synthesis (16 Reference Papers)
All 16 source PDFs have been analyzed and categorized into four structural paradigms:
1. **Query-Blind & Unimodal Spatial Pruning:** *Token Merging (ToMe)*, *VPRune*, *DynamicViT*, *EViT*. (Fast, but risk discarding query-critical small objects/text).
2. **LLM Internal & Deep Attention-Based Selection:** *FastV ("An Image is Worth 1/2 Tokens After Layer 2")*, *VisPruner*, *LLaVA-PruMerge*, *VisionZip*, *PuMer*, *TopV*, *IF-Prune*. (Query-aware, but pruning happens inside the LLM after paying early prefill memory/compute costs).
3. **Query-Aware & Region-Oriented Pruning:** *QuietPrune (CVPR 2026)*, *CROP (Contextual Region-Oriented Visual Token Pruning)*, *MADTP*, *Hierarchical & Query-Aware Pruning*. (Strong task alignment, but localization/cross-attention routines introduce pre-processing latency on edge devices).
4. **High-Resolution & Configuration Scaling:** *LLaVA-UHD*, *VisPCO*. (Highlights token explosion in multi-crop images and Pareto-frontier budget optimization).

### B. Established Research Gap
* **The Pre-Prefill Latency vs. Guidance Quality Trade-off:** Existing query-guided methods add pre-processing overhead that negates wall-clock latency savings on low-VRAM edge accelerators.
* **Compact Backbone Bottlenecks:** In sub-1B parameter models (e.g., `SmolVLM-500M`, `Moondream2`), initial visual token sequence length dominates TTFT and VRAM limits.
* **QTSM-VLM Positioning:** Delivers query-guided pruning via a low-overhead cross-modal scoring kernel prior to deep LLM prefill, maximizing real-world TTFT speedup and VRAM reduction while preserving VQA accuracy.

### C. Completed Documentation
* **Google Doc:** `Major Project Doc - QTSM-VLM Updated Literature Review` (Contains Abstract, Introduction, Problem Domain, 16-paper Literature Review, Taxonomical Comparison Table, Research Gap Analysis, and Methodology).

---

## 3. Mathematical Formulation (Section 3 Specification)

Antigravity should implement the following exact mathematical pipeline for the `QueryGuidedTokenPruner` module:

### Inputs
* Projected visual tokens: $\mathbf{X}_v \in \mathbb{R}^{B \times N_v \times d}$ (or $\mathbf{E}_v$)
* Textual query token embeddings: $\mathbf{X}_t \in \mathbb{R}^{B \times N_t \times d}$ (or $\mathbf{E}_q$)
* Pruning ratio: $\rho \in [0, 1)$, yielding target kept tokens $k = \lfloor (1 - \rho) N_v \rfloor$

### Step 1: Query-to-Visual Cross-Modal Saliency Scoring
Compute pairwise alignment between visual tokens and text tokens using scaled dot-product / cosine attention, aggregated across text tokens:

$$\mathbf{S} = \text{Softmax}\left(\frac{(\mathbf{X}_v \mathbf{W}_Q)(\mathbf{X}_t \mathbf{W}_K)^T}{\sqrt{d_k}}\right) \mathbf{1}_{N_t}$$

*Where $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d_k}$ are lightweight projection weights (or identity matrices in training-free mode), and $\mathbf{1}_{N_t} \in \mathbb{R}^{N_t \times 1}$ sums attention relevance across all query tokens, yielding $\mathbf{S} \in \mathbb{R}^{B \times N_v \times 1}$.*

*(Optional Variant Implemented in Draft)*: Pooled query cosine similarity with 8-connected 2D spatial context smoothing:
$$\hat{S}_j = \alpha S_j + (1 - \alpha) \frac{1}{|\mathcal{N}(j)|} \sum_{m \in \mathcal{N}(j)} S_m$$

### Step 2: Top-$k$ Hard Pruning & Sequence Reconstruction
1. Select indices of top-$k$ highest scoring visual tokens:
   $$\mathcal{I}_{\text{retained}} = \text{Top-k}(\mathbf{S}, k)$$
2. Gather retained visual tokens:
   $$\mathbf{X}_v^{\text{selected}} = \text{Gather}(\mathbf{X}_v, \mathcal{I}_{\text{retained}}) \in \mathbb{R}^{B \times k \times d}$$
3. Concatenate with text prompt tokens for LLM decoder prefill:
   $$\mathbf{Z}_{\text{input}} = [\mathbf{X}_v^{\text{selected}} \,\|\, \mathbf{X}_t] \in \mathbb{R}^{B \times (k + N_t) \times d}$$

---

## 4. Technical Stack & Prerequisites

* **Core Libraries:** `torch`, `transformers`, `accelerate`, `peft`, `bitsandbytes`, `datasets`, `Pillow`
* **Target Edge VLM Backbones:**
  1. `HuggingFaceTB/SmolVLM-500M-Instruct` (or `SmolVLM-256M-Instruct`)
  2. `vikhyatk/moondream2`
  3. `llava-hf/llava-1.5-7b-hf` (4-bit quantized baseline for comparison)
* **Hardware Target Constraints:** Single consumer/edge GPU with $\le 4\text{ GB}$ VRAM (e.g., RTX 3050 / Jetson Orin profile).
* **Evaluation Datasets:**
  * **TextVQA** (Tests preservation of fine-grained spatial text details)
  * **GQA** (Tests compositional visual reasoning)
  * **POPE** (Tests object hallucination resistance under aggressive pruning)

---

## 5. Immediate Action Plan & Next Tasks for Antigravity

When continuing in Antigravity, execute the following tasks in order:

### Task 1: Workspace Initialization & PyTorch Module Implementation
Create a clean local project directory structure:
```text
qtsm-vlm/
├── src/
│   ├── pruner.py          # PyTorch nn.Module implementing QueryGuidedTokenPruner
│   ├── model_wrapper.py   # Forward hooks / wrapper to inject pruner between Projector & LLM
│   └── profiler.py        # TTFT latency, peak VRAM (MB), and FLOPs measurement utilities
├── eval/
│   └── run_benchmarks.py  # Evaluation loop on TextVQA, GQA, and POPE subsets
├── requirements.txt
└── README.md
```
* **Action:** Write `src/pruner.py` implementing both the **Training-Free (Identity Projection)** mode and **Lightweight Trainable ($\mathbf{W}_Q, \mathbf{W}_K$)** mode, plus the 2D spatial smoothing toggle.

### Task 2: Backbone Integration (`SmolVLM` / `Moondream2`)
* **Action:** Inspect the Hugging Face forward pass of `SmolVLM-500M-Instruct` (`vision_model` $\rightarrow$ `connector` $\rightarrow$ `text_model`). Hook `QueryGuidedTokenPruner` immediately after the vision-language connector so the language decoder receives only $k$ visual tokens instead of $N_v$.
* Verify tensor shapes, attention masks (`attention_mask`), and `position_ids` alignment after sequence truncation.

### Task 3: Edge Benchmarking & Ablation Studies
* **Action:** Run baseline (unpruned, $\rho = 0.0$) vs. QTSM-VLM across pruning ratios $\rho \in \{0.50, 0.70, 0.85\}$.
* Record:
  1. **TTFT (ms):** Wall-clock prefill latency (`max_new_tokens=1`).
  2. **Peak VRAM (MB):** `torch.cuda.max_memory_allocated()`.
  3. **Accuracy Retention (%):** Benchmark score compared to uncompressed model.
  4. **Ablations:** Compare Query-Guided vs. Random Pruning vs. Visual-Only (Query-Blind) Pruning.

### Task 4: Complete Remaining Manuscript Sections
* **Section 1 (Introduction):** Align final bulleted contributions with empirical findings.
* **Section 4 (Experimental Setup):** Document hardware specs, baseline models, hyperparameters ($\rho, \alpha, d_k$), and datasets.
* **Section 5 (Results & Discussion):** Populate markdown/LaTeX tables with benchmark metrics and Pareto frontier analysis.