<p align="center">
  <img src="assets/header.svg" width="100%" alt="Machine Learning Projects by Aryan Patyal. Predicting power plant output and grocery demand from real data, tested on dates the models never saw.">
</p>

<p align="center">
  <a href="https://aryan285patyal.github.io/machine-learning-projects/"><img src="https://img.shields.io/badge/View_the_live_site-0f7b5f?style=flat-square&logo=githubpages&logoColor=white" alt="View the live site"></a>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-C7630B?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Jupyter-C4561A?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter">
</p>

Two end to end machine learning projects, covering data cleaning, exploratory analysis, feature engineering, modeling and honest evaluation against simple baselines.

## Projects

<table>
<tr>
<td width="50%" valign="top">

### [Gas turbine energy prediction](gas-turbine-energy-prediction/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gas-turbine-energy-prediction/figures/model-comparison-dark.png">
  <img src="gas-turbine-energy-prediction/figures/model-comparison-light.png" alt="Average error on two unseen years. Baseline 11.7 MWh, lasso 4.3 MWh, neural network 3.3 MWh." width="100%">
</picture>

How much energy will a power plant turbine produce for a planned firing level and the expected weather?

A small neural network explained **94% of the variation** in energy on two unseen years, with 23% less error than lasso.

`neural network` `lasso` `k-means`

**[Project](gas-turbine-energy-prediction/)** · [Notebook](gas-turbine-energy-prediction/gas_turbine_energy_prediction.ipynb) · [Report](https://aryan285patyal.github.io/machine-learning-projects/gas-turbine-energy-prediction.html)

</td>
<td width="50%" valign="top">

### [Walmart demand forecasting](walmart-demand-forecasting/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="walmart-demand-forecasting/figures/model-comparison-dark.png">
  <img src="walmart-demand-forecasting/figures/model-comparison-light.png" alt="Demand tier accuracy on unseen months. Baseline 41%, calendar only 38%, with item and store 66%." width="100%">
</picture>

How much of a perishable item should a store order, before it runs out or spoils?

Naive Bayes reached **66% accuracy** on demand tiers against a 41% baseline, and 96% of predictions landed within one tier.

`Naive Bayes` `k-nearest neighbors`

**[Project](walmart-demand-forecasting/)** · [Notebook](walmart-demand-forecasting/walmart_demand_forecasting.ipynb) · [Report](https://aryan285patyal.github.io/machine-learning-projects/walmart-demand-forecasting.html)

</td>
</tr>
</table>

## Skills shown

| Area | In practice |
|---|---|
| **Modeling** | Neural networks, lasso and linear regression, k-nearest neighbors, Naive Bayes, k-means clustering |
| **Evaluation** | Splits by date, separate validation data for tuning, baselines for every model, error analysis |
| **Data work** | Joining several sources, wide to long reshaping, lag and rolling features, range checks against cited limits |
| **Tools** | Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter |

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
