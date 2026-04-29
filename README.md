# Krishna Swaminathan Bug Fixing Assignment

## Overview
Four notebooks implementing three pipelines for automated Java bug fixing:
- **Pipeline A**: SentencePiece tokenizer - T5-small pre-training (span corruption) - fine-tuning
- **Pipeline B**: Same tokenizer/architecture - fine-tuning from scratch (no pre-training)
- **RAG**: CodeBERT retriever + FAISS + Qwen2.5-Coder-1.5B-Instruct (zero-shot + 3-shot)

## Notebooks (run in order)

| Notebook | What it does | Est. runtime |
|---|---|---|
| `01_tokenizer_and_pretrain.ipynb` | Train SentencePiece tokenizer, pre-train T5-small | ~3–4 hrs |
| `02_finetune_pipelines_AB.ipynb` | Fine-tune A (pre-trained) and B (scratch) | ~2 hrs each |
| `03_rag_comparison.ipynb` | Build FAISS index, run zero-shot & RAG eval | ~3–4 hrs |
| `04_analysis_and_report.ipynb` | Generate all tables and figures for report | ~10 min |

## Setup

### 1. Open in Google Colab
Upload notebooks to Colab or clone from your repo. Select **Runtime → Change runtime type → T4 GPU**.

### 2. Google Drive
Each notebook mounts your Drive at:
```
/content/drive/MyDrive/bug_fix_assignment/
```
All checkpoints, models, and results are saved there automatically.

### 3. Run cells top-to-bottom
Every stage is checkpointed. If Colab disconnects:
- Re-mount Drive (run cell 0)
- Re-install deps (run cell 1)
- Re-run the cell that loads the tokenizer/model
- The training loop will detect the checkpoint and resume

## RAG Evaluation Note (Zero-shot & 3-shot)

Due to inference time constraints, the zero-shot and RAG 3-shot evaluations were run on a **random sample of 500 test examples** rather than the full test set (~6,500 examples). Running all examples through Qwen2.5-Coder-1.5B-Instruct would take over 30 hours on a single T4 GPU, which is not feasible within Colab's session limits.

The 500 samples were drawn with a fixed random seed to ensure reproducibility. Both zero-shot and RAG results are reported on the same 500-sample subset so the comparison between them remains fair. Pipeline A and Pipeline B (T5-small) were evaluated on the full test set, as T5 inference is significantly faster.

## Directory Structure (on Drive)

```
bug_fix_assignment/
├── tokenizer/
│   ├── spm_unigram_16k.model      ← trained SentencePiece model
│   └── spm_unigram_16k.vocab
├── data/
│   ├── csn_java_50k_raw.json      ← CodeSearchNet 50K methods
│   ├── pretrain_filtered.json     ← filtered (10–512 tok) token IDs
│   └── bugfix_dataset.json        ← CodeXGLUE train/valid/test
├── pretrained_model/
│   ├── pretrain_ckpt_latest.pt    ← resumable checkpoint
│   ├── pretrain_epoch1.pt         ← per-epoch checkpoints
│   ├── pretrain_epoch2.pt
│   ├── pretrain_epoch3.pt
│   ├── pretrained_final.pt        ← final pre-trained weights
│   └── pretrain_loss_log.json
├── finetune_A/
│   ├── pipeline_A_latest.pt       ← resumable checkpoint
│   ├── pipeline_A_best.pt         ← best validation loss
│   └── pipeline_A_loss.json
├── finetune_B/
│   ├── pipeline_B_latest.pt
│   ├── pipeline_B_best.pt
│   └── pipeline_B_loss.json
├── rag/
│   ├── faiss_index.bin            ← CodeBERT FAISS index
│   ├── train_embeddings.npy
│   ├── zeroshot_preds.json        ← predictions on 500-sample subset
│   └── rag_preds.json             ← predictions on 500-sample subset
├── eval/
│   ├── results.json               ← all metrics
│   ├── preds_A.json
│   ├── preds_B.json
│   └── all_results_comparison.png
└── report_figures/
    ├── fig1_pretrain_loss.png
    ├── fig2_finetune_comparison.png
    └── fig3_main_results.png
```

## Key Design Decisions

**Tokenizer:** SentencePiece Unigram (16K vocab) trained on ~50K CodeSearchNet Java methods. Includes all T5 special tokens: `<pad>`, `</s>`, `<unk>`, and 100 sentinel tokens `<extra_id_0>–<extra_id_99>`. The **same tokenizer** is used for all pipelines.

**Model:** T5Config defined manually (not from a pre-trained checkpoint), matching T5-small: 6 enc + 6 dec layers, d_model=512, d_ff=2048, 8 heads, ~60M parameters.

**Pre-training:** 3 epochs, span corruption (15% rate), no validation split, final checkpoint used.

**Fine-tuning:** 10 epochs, LR=5e-4, batch=16, best-validation checkpoint used for evaluation. Prefix: `"fix bug: "` prepended to buggy method.

**Retriever:** CodeBERT (`microsoft/codebert-base`) with mean-pooling over non-padding tokens → L2-normalized 768-d vectors → FAISS IndexFlatIP (cosine similarity). Justified because CodeBERT was pre-trained on code with masked LM and bimodal (code+docstring) objectives, giving semantically meaningful code embeddings.

**Evaluation:** CodeBLEU (Java, equal weights) + exact match. Pipelines A & B evaluated on the full test set; zero-shot and RAG evaluated on a 500-sample random subset (fixed seed) due to Qwen inference time constraints.

## Dependencies

```
sentencepiece
datasets
transformers>=4.38
accelerate
faiss-cpu
codebleu
torch>=2.0
matplotlib
numpy
```

All installed automatically in each notebook.

---