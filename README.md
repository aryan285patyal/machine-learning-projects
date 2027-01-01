# Machine Learning Projects

Two end to end machine learning projects by **Aryan Patyal**, covering data cleaning, exploratory analysis, feature engineering, modeling and honest evaluation on data the models never saw.

**[View the rendered reports](https://aryan285patyal.github.io/machine-learning-projects/)**

| Project | Question | Methods | Result on unseen data |
|---|---|---|---|
| [**Gas turbine energy prediction**](gas-turbine-energy-prediction/) | How much energy will a power plant turbine produce for a given firing level and weather? | k-means, lasso regression, neural network | **R² 0.94**, average error 3.3 MWh (2.4% of average output) |
| [**Walmart demand forecasting**](walmart-demand-forecasting/) | How much of a perishable item should a store order? | Naive Bayes, k-nearest neighbors | **66% accuracy** on demand tiers against a 41% baseline |

---

## Gas turbine energy prediction

[![Predicted energy as the air gets warmer, lasso against neural network](gas-turbine-energy-prediction/figures/what_if_lasso_vs_network.png)](gas-turbine-energy-prediction/)

Five years of hourly sensor data from a power plant (36,733 readings). Lasso (left) can only give ambient temperature one fixed effect. The neural network (right) learned that warm air costs far more energy when the turbine is firing hot. It cut the average error by 72% against the baseline and 23% against lasso.

[Project page](gas-turbine-energy-prediction/) · [Notebook](gas-turbine-energy-prediction/gas_turbine_energy_prediction.ipynb) · [Full report](https://aryan285patyal.github.io/machine-learning-projects/gas-turbine-energy-prediction.html)

## Walmart demand forecasting

[![Confusion matrices for the two Naive Bayes versions](walmart-demand-forecasting/figures/naive_bayes_confusion.png)](walmart-demand-forecasting/)

Daily sales of three high volume food items across 10 stores. Calendar features alone (left) did worse than always guessing the most common tier. Adding which item and store each row belongs to (right) raised accuracy from 38% to 66%, and 96% of predictions landed within one tier of the truth.

[Project page](walmart-demand-forecasting/) · [Notebook](walmart-demand-forecasting/walmart_demand_forecasting.ipynb) · [Full report](https://aryan285patyal.github.io/machine-learning-projects/walmart-demand-forecasting.html)

---

## Skills shown

- **Modeling:** neural networks (MLP), lasso and linear regression, k-nearest neighbors, Naive Bayes, k-means clustering
- **Evaluation:** splits by date, separate validation data for tuning, comparison with simple baselines, error analysis
- **Data work:** joining multiple sources, wide to long reshaping, lag and rolling features, range checks against cited limits
- **Tools:** Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter

## Run it yourself

```bash
git clone https://github.com/aryan285patyal/machine-learning-projects.git
cd machine-learning-projects
pip install -r requirements.txt
jupyter lab
```

The gas turbine data is included. The Walmart data has to be downloaded from Kaggle first, see [the data instructions](walmart-demand-forecasting/data/README.md).

## About

Built for DAT 402 (Machine Learning for Data Science) at Arizona State University, Fall 2026. I am a Computer Science major with a Data Science minor.

[GitHub profile](https://github.com/aryan285patyal)
