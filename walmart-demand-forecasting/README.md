# Forecasting Walmart Demand for Perishable Goods

**How much of a perishable item should a store order?** Order too much and it spoils. Order too little and customers leave empty handed.

This project uses real Walmart sales data to predict a demand tier (Low, Normal or High) and the number of units sold, for three high volume food items across 10 stores in California, Texas and Wisconsin.

[Notebook](walmart_demand_forecasting.ipynb) · [Full rendered report](https://aryan285patyal.github.io/machine-learning-projects/walmart-demand-forecasting.html) · [All projects](../)

## Results

Trained on January 2014 to June 2015, with July to December 2015 held out for tuning k. Tested on January to May 2016.

| Task | Model | Score | Baseline |
|---|---|---|---|
| Demand tier | **Naive Bayes with item and store** | **66.3% accuracy** | 41.2% (always guess the most common tier) |
| Demand tier | Naive Bayes, calendar only | 37.6% accuracy | 41.2% |
| Units sold | k-nearest neighbors (k = 30) | RMSE 18.47, R² 0.60 | RMSE 18.40 (repeat last week's sales) |

The classifier clearly beats its baseline. **The kNN regressor does not:** it only matches the simple rule of repeating last week's sales. The notebook breaks down why.

## Key findings

**1. Weekends sell 41% more than weekdays.** Cultural and sporting events also sit above average, while national holidays fall slightly below it.

![Distribution of units sold and mean units by day type](figures/demand_by_day_type.png)

**2. Which item and store matters more than the kind of day.** Calendar features alone lost to the baseline. Adding item and store took accuracy from 38% to 66%, and only 4% of predictions missed by two tiers.

![Confusion matrices for both Naive Bayes versions](figures/naive_bayes_confusion.png)

**3. One unstable product shaped the whole dataset.** The best selling item had a launch ramp in 2011, a spike in 2013 and 1,818 unexplained zero sale days after that. Tracing this led to using only data from 2014 onward.

![Average daily units sold by month for each item](figures/sales_by_item.png)

**4. Averaging hides the busiest days.** With 30 neighbors, kNN pulls predictions toward the middle and misses the extremes that matter most for ordering.

![Training and validation error for each value of k](figures/knn_choosing_k.png)

## Approach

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
