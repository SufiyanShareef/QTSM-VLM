# QTSM-VLM

**Query-Guided Visual Token Pruning for Low-Latency Edge Vision-Language Models**

## Project Structure

```text
WorkSpace/
├── configs/
│   └── default.yaml              # Default pruner, model, and benchmark configuration
├── notebooks/
│   └── qtsm_vlm_colab.ipynb      # Ready-to-run Google Colab notebook
├── src/
│   ├── pruner/
│   │   ├── __init__.py
│   │   └── qtsm_pruner.py        # QueryGuidedTokenPruner PyTorch module
│   ├── models/                   # Hugging Face VLM wrappers & forward hooks (Step 2)
│   └── benchmarks/               # TTFT, peak VRAM, and VQA evaluation scripts (Step 3)
├── tests/
│   └── test_qtsm_pruner.py       # Unit tests & zero-gradient latency check
├── .gitignore
└── requirements.txt
```

## Quick Start (Google Colab)

1. Push this repository (excluding `Papers/` and `.venv/`, already listed in `.gitignore`) to GitHub.
2. Open [notebooks/qtsm_vlm_colab.ipynb](notebooks/qtsm_vlm_colab.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**).
3. Update `REPO_URL` in cell 2 and run all cells to verify `tests/test_qtsm_pruner.py` on GPU.
