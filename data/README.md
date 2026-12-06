# Dataset

The study uses the public credit-card fraud dataset published by the Machine Learning Group at Université Libre de Bruxelles:

Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence, 2015.

The file is distributed through [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). This repository does not include it. Kaggle's terms apply to the download.

Save the file at:

```text
data/raw/creditcard.csv
```

The raw file used in the notebooks has 284,807 rows and 31 columns. `Class` is 1 for fraud and 0 for a legitimate transaction. `Time` is elapsed seconds. `V1` through `V28` are anonymized PCA features.
