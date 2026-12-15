# Deep Learning Final Project — AI-Generated Text Detection (HC3)
**Alexandria National University**

A reproducible binary classification system comparing **RNN** and **LSTM** models built and trained from scratch against pretrained **BERT (`bert-base-uncased`)** and **RoBERTa (`roberta-base`)** transformer encoders on the English **HC3** dataset (`0 = Human`, `1 = ChatGPT`), investigating text preprocessing, hyperparameter tuning, classification heads, and frozen-encoder vs. selective fine-tuning.

---

## 1. Project Structure

```text
Deep learning Project/
├── main.ipynb                   # Notebook 1: Data loading, deduplication, 70/10/20 split, NLTK preprocessing, vocabs & tokenizers
├── rnn_lstm.ipynb               # Notebook 2: RNN & LSTM from scratch + 8 controlled validation experiments
├── bert_roberta.ipynb           # Notebook 3: BERT & RoBERTa (required & alt heads, 10 frozen + 2 fine-tuned experiments)
├── evaluation_inference.ipynb   # Notebook 4: Untouched test-set evaluation, curves, confusion matrices, error analysis & live inference
├── Technical_Report.pdf         # Final PDF Technical Report (and editable Technical_Report.html)
├── requirements.txt             # Python dependencies
├── data/
│   ├── all.jsonl                # English HC3 raw dataset (Hello-SimpleAI/HC3)
│   ├── split_ids.json           # Fixed question-level split IDs (seed = 42)
│   ├── train_cleaned.csv        # 70% Train split (33,418 samples — raw `text` & NLTK `clean_text`)
│   ├── val_cleaned.csv          # 10% Validation split (4,752 samples)
│   ├── test_cleaned.csv         # 20% Untouched Test split (9,560 samples)
│   ├── vocab_raw.json           # 20,000-word vocabulary built strictly from train raw text
│   ├── vocab_cleaned.json       # 20,000-word vocabulary built strictly from train preprocessed text
│   ├── tokenizer_info.json      # Documented vocabulary & pretrained tokenizer configurations
│   ├── rnn_lstm_logs.json       # Training/validation loss, accuracy & runtime logs for RNN & LSTM
│   ├── bert_roberta_logs.json   # Training/validation loss, accuracy & runtime logs for BERT & RoBERTa
│   └── test_eval_results.json   # Final untouched test-set metrics & confusion matrix counts
├── checkpoints/                 # Per-epoch (`*_epoch{k}.pt`) and best validation (`*_best.pt`) checkpoints
└── figures/                     # Generated EDA, training curve, LR comparison, confusion matrix & error analysis plots
```

---

## 2. Reproducible Execution Instructions

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Place the English HC3 dataset** (`all.jsonl` from `https://huggingface.co/datasets/Hello-SimpleAI/HC3`) inside `data/all.jsonl`.
3. **Execute the notebooks in order** (all notebooks fix `SEED = 42` across `random`, `numpy`, `scikit-learn`, and `torch`):
   - **Step 1 — `main.ipynb`:** Filters 23,865 eligible questions (47,730 balanced answers), groups 1,659 duplicate questions/answers into 22,206 unique groups, creates the stratified 70% / 10% / 20% split (`data/split_ids.json`), applies NLTK preprocessing (`lowercase`, punctuation removal, stop-word removal, WordNet lemmatization), and builds training-only vocabularies.
   - **Step 2 — `rnn_lstm.ipynb`:** Builds `RNNClassifier` and `LSTMClassifier` from scratch and runs 8 controlled experiments (raw vs. preprocessed, `lr = 1e-3` vs. `3e-4`, `hidden_dim = 128` vs. `64`), saving checkpoints after every epoch and selecting the best on validation data.
   - **Step 3 — `bert_roberta.ipynb`:** Builds `TransformerClassifier` using the 768-dim first-token representation (`[CLS]` / `<s>`) and required `768 -> 512 -> 256 -> 128 -> 64 -> 1` head, compares frozen-encoder training across raw/preprocessed text, learning rates, dropout, and an alternative `768 -> 128 -> 1` head, then fine-tunes the top 2 encoder layers (`layers 10 & 11`).
   - **Step 4 — `evaluation_inference.ipynb`:** Evaluates the 8 best validation-selected models on the untouched test set (`threshold = 0.5`, positive class `1 = AI`), generates all required figures in `figures/`, performs topic & length error analysis, and provides `predict_ai_text(...)` for inference.

---

## 3. Summary of Final Untouched Test-Set Results (`9,560` Samples)

| Model | Input Variant | Selected Checkpoint | Accuracy | Precision | Recall | Specificity | F1-Score | Inference Time (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoBERTa** | **Raw** | `roberta_raw_finetune_req_lr2e-5` | **0.9977** | **0.9967** | **0.9987** | **0.9967** | **0.9977** | 806.39s |
| **BERT** | **Raw** | `bert_raw_finetune_req_lr2e-5` | **0.9899** | 0.9819 | 0.9981 | 0.9816 | **0.9899** | 810.33s |
| **LSTM** | **Raw** | `lstm_raw_lr1e-3_h64` | **0.9821** | 0.9796 | 0.9847 | 0.9795 | **0.9822** | **1.68s** |
| **RNN** | **Raw** | `rnn_raw_lr1e-3_h64` | **0.9746** | 0.9735 | 0.9757 | 0.9734 | **0.9746** | 1.71s |
| **RoBERTa** | Preprocessed | `roberta_clean_frozen_req_lr1e-3_d0.2` | 0.9537 | 0.9560 | 0.9510 | 0.9563 | 0.9535 | 492.25s |
| **BERT** | Preprocessed | `bert_clean_frozen_req_lr1e-3_d0.2` | 0.9522 | 0.9484 | 0.9565 | 0.9479 | 0.9524 | 498.47s |
| **LSTM** | Preprocessed | `lstm_clean_lr1e-3_h128` | 0.9440 | 0.9357 | 0.9536 | 0.9345 | 0.9446 | 3.05s |
| **RNN** | Preprocessed | `rnn_clean_lr1e-3_h128` | 0.9309 | 0.9492 | 0.9105 | 0.9513 | 0.9294 | 1.89s |

> **Authorship Disclaimer:** Predictions produced by these classifiers are probabilistic estimates learned from HC3 patterns and are **not proof of authorship**.
