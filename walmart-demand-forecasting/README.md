<p align="center">
  <img src="figures/header.svg" width="100%" alt="Walmart Demand Forecasting. 66% tier accuracy against a 41% baseline, across 10 stores in 3 states.">
</p>

<p align="center">
  <b><a href="walmart_demand_forecasting.ipynb">Notebook</a></b> ·
  <b><a href="https://aryan285patyal.github.io/machine-learning-projects/walmart-demand-forecasting.html">Full report</a></b> ·
  <b><a href="../README.md">All projects</a></b>
</p>

This project uses real Walmart sales data to predict a demand tier (Low, Normal or High) and the number of units sold, for three high volume food items across 10 stores in California, Texas and Wisconsin.

## Results

Trained on January 2014 to June 2015, with July to December 2015 held out for tuning k. Tested on January to May 2016.

| Task | Model | Score | Baseline |
|---|---|---|---|
| Demand tier | **Naive Bayes with item and store** | **66.3% accuracy** | 41.2% (always guess the most common tier) |
| Demand tier | Naive Bayes, calendar only | 37.6% accuracy | 41.2% |
| Units sold | k-nearest neighbors (k = 30) | RMSE 18.47, R² 0.60 | RMSE 18.40 (repeat last week's sales) |

> [!NOTE]
> The classifier clearly beats its baseline. **The kNN regressor does not:** it only matches the simple rule of repeating last week's sales. The notebook breaks down why.

## Key findings

### 1. Weekends sell 41% more than weekdays

Cultural and sporting events also sit above average, while national holidays fall slightly below it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/demand-by-day-type-dark.png">
  <img src="figures/demand-by-day-type-light.png" alt="Mean units sold by day type. Weekends are highest at 49, weekdays lowest at 35, and the average is 39." width="100%">
</picture>

### 2. Which item and store matters more than the kind of day

Calendar features alone lost to the baseline. Adding item and store took accuracy from 38% to 66%, and only 4% of predictions missed by two tiers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/confusion-dark.png">
  <img src="figures/confusion-light.png" alt="Confusion matrices. Calendar features alone are right 38% of the time. Adding item and store raises it to 66%." width="100%">
</picture>

### 3. One unstable product shaped the whole dataset

The best selling item had a launch ramp in 2011, a spike in 2013 and 1,818 unexplained zero sale days after that. Tracing this led to using only data from 2014 onward.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sales-by-item-dark.png">
  <img src="figures/sales-by-item-light.png" alt="Monthly sales per item. FOODS_3_090 spikes in 2013 and dips close to zero, while the other two items stay steady." width="100%">
</picture>

### 4. Averaging hides the busiest days

With 30 neighbors, kNN pulls predictions toward the middle and misses the extremes that matter most for ordering.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/choosing-k-dark.png">
  <img src="figures/choosing-k-light.png" alt="Training and validation error for each number of neighbors. Validation error is lowest at 30." width="100%">
</picture>

## Approach

```mermaid
flowchart LR
    A["Sales, calendar<br>and price files"] --> B["Join and<br>reshape"]
    B --> C["Trace zeros and<br>level shifts"]
    C --> D["Day type, lag and<br>rolling features"]
    D --> E["Split by date"]
    E --> F["Naive Bayes<br>demand tier"]
    E --> G["k-nearest neighbors<br>units sold"]
    F --> H["Compare with<br>baselines"]
    G --> H
```

1. **Data:** joined sales, calendar and price files, then reshaped 1,941 daily columns into one row per item, store and day.
2. **Cleaning:** traced unusual zeros and level shifts to their source before deciding what to drop. 25,980 rows remain after feature engineering.
3. **Features:** day type, sales on the same weekday last week, and a 28 day rolling average that uses only past days.
4. **Splitting by date:** a random split would let the models learn from the future.
5. **Modeling:** Naive Bayes for the tier and kNN for the quantity, each compared with a simple baseline.

## Limitations and next steps

- Only three items are covered, and their real names are hidden in the dataset.
- The zero sale days cannot be confirmed as real or missing, so they were kept.
- The next step is to predict a high quantile of the neighbors instead of their average, since running out costs more than a little spoilage.

## Data

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) on Kaggle. The files are not included here. See [`data/README.md`](data/README.md) for how to get them.
