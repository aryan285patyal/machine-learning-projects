# Getting the data

The M5 files are not stored in this repository, because they are large and shared by Kaggle under the competition's own rules.

1. Sign in to Kaggle and accept the rules on the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) page.
2. Download the data and unzip it.
3. Put these three files in this folder:

```
data/
├── calendar.csv
├── sales_train_evaluation.csv
└── sell_prices.csv
```

With the Kaggle command line tool, from this folder:

```bash
kaggle competitions download -c m5-forecasting-accuracy
unzip m5-forecasting-accuracy.zip
```
