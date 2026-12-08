# Disease Prediction from Medical Data

CodeAlpha Machine Learning Internship · Task 4

This project compares three classifiers on the Wisconsin Diagnostic Breast Cancer benchmark. Each sample has 30 numeric measurements derived from a digitized fine-needle aspirate. The target encodes benign as `0` and malignant as `1`. The model is for educational benchmarking and has no clinical validation.

## Quick start

Tested with Python 3.12. Run these commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python predict.py --index 0
python train.py
```

The prediction command takes a zero-based row index in [dataset.csv](dataset.csv). It prints the recorded class, predicted class, and model-estimated probability for the malignant class. Load serialized models only from trusted sources.

## How it was evaluated

A stratified 80/20 split with seed 42 separates 455 training and 114 test samples. Median imputation and standardization are fitted inside each model pipeline. Five-fold stratified cross-validation on the training set compares logistic regression, support vector classification, and random forest by mean ROC-AUC. The winning pipeline is refitted on all training rows and evaluated on the held-out test set.

| Held-out metric | Result |
| --- | ---: |
| Accuracy | 96.49% (110/114) |
| ROC-AUC | 0.9960 |
| Malignant precision | 97.50% |
| Malignant recall | 92.86% |
| Malignant F1 | 95.12% |

Logistic regression won with a mean cross-validation ROC-AUC of 0.9958. The test set contained 42 malignant and 72 benign samples. The model missed 3 malignant samples and flagged 1 benign sample as malignant.

[Full metrics](metrics.json) · [ROC curve](roc.png) · [Saved pipeline](model.joblib)

![Held-out confusion matrix showing 71 true negatives, 1 false positive, 3 false negatives and 39 true positives](confusion.png)

## Dataset attribution

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5DW2B) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The bundled CSV is exported from scikit-learn's copy. It omits specimen identifiers, uses scikit-learn's feature names, and encodes malignant as `1`.
