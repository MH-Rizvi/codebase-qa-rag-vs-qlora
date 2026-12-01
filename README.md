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