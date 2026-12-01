# Codebase Q&A Assistant: RAG vs. QLoRA

**Authors:** Syed Muhammad Rizvi, Hamnah Irfan (Stony Brook University)  
**Base Model:** `mistralai/Mistral-7B-Instruct-v0.2` (4-bit NF4) | **Retriever:** `all-MiniLM-L6-v2` ($k=3$)

A grounded technical documentation Q&A system and controlled empirical benchmark comparing **Retrieval-Augmented Generation (RAG)** against **Quantized Low-Rank Adaptation (QLoRA)** on a 10,000-word specialized software codebase (**RoutAura**).

![System Architecture](figures/04_routaura_system_architecture.png)

## Benchmark Summary

| Model Configuration | Final MCQ (60 Qs) | Rotation Diagnostic Avg | Qualitative Rubric (80 pts) |
| :--- | :---: | :---: | :---: |
| **Zero-Shot Baseline** (`Mistral-7B-Instruct-v0.2`) | 65.00% (39/60) | 55.83% | 17.50% (14/80) |
| **QLoRA Run001** (276 Q&A pairs, Epoch 2) | 58.33% (35/60) | 51.25% | 43.75% (35/80) |
| **QLoRA Run002** (1,237 augmented pairs, Epoch 1) | 61.67% (37/60) | **60.00%** | 63.75% (51/80) |
| **Semantic RAG** (Base + `all-MiniLM-L6-v2`, $k=3$) | **85.00% (51/60)** | — | **91.25% (73/80)** |

![MCQ Benchmark Accuracy](figures/01_mcq_benchmark_accuracy.png)

## Key Findings

- **Style & Format vs. Factual Recall:** QLoRA fine-tuning eliminated domain hallucinations from the zero-shot baseline (`17.50%` $\rightarrow$ `63.75%` qualitative score) and improved option-order robustness across 4-way rotations (`60.00%`), but struggled to retain granular codebase identifiers without overfitting.
- **RAG Superiority on Technical Documentation:** Grounding the frozen 4-bit base model in top-$k=3$ cosine-similar chunks achieved **85.00% MCQ accuracy** and **91.25% on a 4-axis human evaluation rubric** (`18/20` factual correctness, `18/20` hallucination control) with zero weight updates.

## Methodology & Pipeline

1. **Knowledge Base & Chunking:** Structured the RoutAura technical documentation into 67 semantic chunks (`knowledge_base/routaura_knowledge_base.md`, `data/chunks/knowledge_chunks.json`).
2. **Dataset Curation & Augmentation:** Curated 276 domain Q&A pairs (`train.json`) and expanded them to 1,237 training examples (`train_v2.json`) using paraphrase and MCQ augmentation (`seed=42`), formatted with Mistral `[INST]` prompt-masked cross-entropy loss.
3. **QLoRA Fine-Tuning:** Trained 4-bit NF4 quantized `Mistral-7B-Instruct-v0.2` with rank $r=16$ LoRA adapters targeting attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) on a single T4 GPU.
4. **Semantic RAG Pipeline:** Embedded all 67 chunks into `384-d` vectors using `sentence-transformers/all-MiniLM-L6-v2` (`rag/embeddings.npy`) and injected top-$k=3$ cosine-retrieved passages into the base model prompt at inference time.
5. **Multi-Axis Evaluation:** Evaluated all models across a 60-question held-out MCQ test set (`data/mcq/mcq_final_test.json`), a 4-way option-rotation robustness diagnostic (`data/rotations/`), and a 20-question blind manual rubric (`results/human_evaluation/`).

## Repository Structure

```text
codebase-qa-rag-vs-qlora/
├── final_project_report.pdf              # Full 8-page NeurIPS-style technical report
├── figures/                              # Architecture & benchmark charts
│   ├── 01_mcq_benchmark_accuracy.png
│   └── 04_routaura_system_architecture.png
├── code/notebooks/
│   └── finetuning_and_RAG.ipynb          # End-to-end Google Colab notebook (QLoRA + RAG)
├── scripts/                              # Data chunking, augmentation, tokenization & eval scripts
├── knowledge_base/
│   └── routaura_knowledge_base.md        # Source technical documentation
├── data/                                 # Q&A splits, tokenized datasets, chunks, MCQs & rotations
├── rag/                                  # Precomputed 384-d embeddings & retrieval config
└── results/                              # Predictions, rotation summaries & human rubric scores
```
## Interactive Demo
https://github.com/user-attachments/assets/7a807bf5-0cdb-494e-bd51-4ed00d149391