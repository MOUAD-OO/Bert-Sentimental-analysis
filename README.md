# BERT Sentiment Analysis

This project compares two approaches to binary sentiment classification on SST-2: fine-tuning the pre-trained `bert-base-uncased` model and a TF-IDF feature model with logistic regression. The research notebook walks through data loading, text preparation, training, model selection, test evaluation, and single-sentence predictions.

## Approaches

### Fine-tuned BERT

1. Load the SST-2 training and validation splits and a labeled test split.
2. Tokenize the text with BERT's tokenizer, producing token IDs and attention masks.
3. Wrap examples in PyTorch datasets and batch them with dynamic padding.
4. Fine-tune the pre-trained BERT classifier for five epochs using AdamW.
5. Select the checkpoint with the lowest validation loss and evaluate it on the test set.

BERT can use CUDA, Apple MPS, or CPU depending on the available hardware.

### TF-IDF + Logistic Regression

1. Represent each review as a sparse vector of weighted text features.
2. Build lowercase word and bigram features, retaining features found in at least two training examples. The vectorizer learns its vocabulary and IDF weights from training text only.
3. Transform validation and test text with that same fitted vectorizer to avoid data leakage.
4. Train logistic-regression candidates for `C` values `0.1`, `0.3`, `1`, `3`, `10`, and `30`; select the value with the best validation accuracy.
5. Evaluate the selected classifier once on the held-out test set.

The notebook uses sublinear term frequency, L2 normalization, and a token pattern that keeps contractions and the `!` and `?` punctuation marks.

## Dataset compatibility check

Before modeling, the notebook checks that the SST-2 (GLUE) training split from `stanfordnlp/sst2` and the SetFit test split from `SetFit/sst2` both contain text and both sentiment labels (`0` = Negative, `1` = Positive). It reports the split sizes, label counts, and any distinct text examples shared between the splits after trimming whitespace and ignoring case. Shared examples are reported for review because overlap can make test metrics optimistic.

## Saved test results

The table reports the metrics from the notebook's existing test-evaluation cell outputs. Both models were evaluated on the same 1,821 examples. Precision and recall are for the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned BERT | 0.9347 | 0.9341 | 0.9351 | 0.9346 |
| TF-IDF + Logistic Regression | 0.8336 | 0.8086 | 0.8735 | 0.8398 |

BERT is stronger overall in these saved test results, improving accuracy by 0.1011 and F1-score by 0.0948. TF-IDF remains a useful traditional baseline and achieved positive-class recall of 0.8735. The validation search selected `C = 30` for logistic regression, with validation accuracy `0.8280`.

The confusion matrices are ordered by true/predicted labels Negative, Positive:

- BERT: `[[852, 60], [59, 850]]`
- TF-IDF + Logistic Regression: `[[724, 188], [115, 794]]`

These are saved notebook results rather than a new training run. In particular, the BERT training cell's saved output shows that its run was interrupted; reproduce the reported BERT metrics by completing training and rerunning the evaluation cells.

## Running the notebook

Open [Research_notebook.ipynb](./Research_notebook.ipynb) in Jupyter or VS Code and run the cells in order. The notebook downloads the SST-2 data and pre-trained BERT model from Hugging Face, so an internet connection is needed. It uses Python packages including PyTorch, Transformers, pandas, scikit-learn, tqdm, NumPy, and Matplotlib. The `nvidia-smi` cell is an optional NVIDIA-only diagnostic and can be skipped on systems without NVIDIA GPUs.
