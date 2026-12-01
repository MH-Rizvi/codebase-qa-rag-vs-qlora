# RoutAura Domain-Specific Chatbot — Code & Artifacts

**Authors:** Syed Muhammad Rizvi, Hamnah Irfan  
**Base Model:** `mistralai/Mistral-7B-Instruct-v0.2` (4-bit NF4 QLoRA)  
**RAG Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (top-k = 3)

## Directory Overview

- **`notebooks/`**: Single end-to-end Google Colab notebook (`finetuning_and_RAG.ipynb`, with saved execution outputs) covering QLoRA fine-tuning (`Run001`, `Run002`), MCQ and rotation benchmark inference, qualitative generation, and the complete RAG pipeline (`all-MiniLM-L6-v2` embeddings, cosine similarity, top-$k=3$ retrieval).
- **`scripts/`**: Local Python pipeline for chunking the RoutAura knowledge base, generating/merging/splitting the 307 Q&A pairs (`seed=42`), building the 1,237-example augmented dataset (`Run002`), tokenizing with Mistral prompt masking, generating the 60-question MCQ benchmarks and 4-way option rotations, and running local checkpoint evaluations.
- **`knowledge_base/`**: Source technical documentation (`routaura_knowledge_base.md`, ~10,000 words).
- **`data/`**: Cleaned Q&A splits (`train.json`, `train_v2.json`, `validation.json`), tokenized datasets, 67 paragraph chunks (`chunks/knowledge_chunks.json`), diagnostic/final 60-question MCQ benchmarks, 4-way rotation files, and the 10 human-evaluation prompts.
- **`rag/`**: Precomputed normalized $67 \times 384$ chunk embeddings (`embeddings.npy`) and configuration metadata (`embedding_config.json`).
- **`results/`**: Training/validation loss histories, MCQ benchmark predictions/summaries, 4-way rotation experiment summaries, RAG evaluation outputs (`rag_final_test.json`), and manual rubric evaluations (`human_evaluation/all_models_comparison.json`).

*(Note: Trained LoRA adapter weights (`checkpoints/`) are omitted from this archive to keep the submission compact and are stored in the linked Google Drive/Colab workspace.)*