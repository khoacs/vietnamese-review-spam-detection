# Vietnamese review spam detection

A text-only baseline for predicting whether a Vietnamese e-commerce review is labeled as spam in ViSpamReviews v2. The script fits TF-IDF and logistic regression on the supplied training split and scores the supplied development split.

## Method

The pipeline lowercases comments, normalizes Unicode and whitespace, and preserves Vietnamese diacritics. TF-IDF uses single tokens and adjacent token pairs that appear in at least two training reviews. Logistic regression uses `C=1.0`. A majority-class classifier provides a reference point.

## Development results

The training split has 14,306 reviews. The development split has 1,590, of which 407 are labeled spam. The table shows development results only.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority class (non-spam) | 74.40% | 0.00% | 0.00% | 0.00% |
| TF-IDF + logistic regression | 84.59% | 84.03% | 49.14% | 62.02% |

The text model caught 200 of 407 spam reviews and incorrectly flagged 38 non-spam reviews. Precision is reported as zero for the majority-class classifier because it makes no positive predictions. The labels capture the dataset's annotation rules, which include irrelevant and seller-focused comments as well as suspected fake reviews. [Dataset paper](https://arxiv.org/abs/2405.13292)

## Run the baseline

Obtain `train.csv` and `dev.csv` through the [ViSpamReviews v2 dataset page](https://huggingface.co/datasets/sonlam1102/vispamdetection2) and place them in `data/` at the repository root. Review the dataset provider's access and use terms. The data directory is ignored by Git.

In a Python virtual environment, run these commands from the repository root:

```sh
python -m pip install scikit-learn==1.9.1
python text_baseline.py
```
