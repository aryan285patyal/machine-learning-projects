<p align="center">
  <img src="figures/header.svg" width="100%" alt="Gas Turbine Energy Prediction. R² 0.94 on two unseen years, 3.3 MWh average error, 36,733 hourly readings.">
</p>

<p align="center">
  <b><a href="gas_turbine_energy_prediction.ipynb">Notebook</a></b> ·
  <b><a href="https://aryan285patyal.github.io/machine-learning-projects/gas-turbine-energy-prediction.html">Full report</a></b> ·
  <b><a href="../README.md">All projects</a></b>
</p>

A plant operator has to commit output to the grid ahead of time. This project estimates that output from five inputs, using hourly sensor data from a gas turbine in Turkey (36,733 readings, 2011 to 2015).

## Results

Trained on 2011 to 2013, tested once on 2014 and 2015.

| Model | Average error (MAE) | RMSE | R² |
|---|---|---|---|
| Baseline (training average) | 11.71 MWh | 14.98 MWh | 0.00 |
| Lasso regression | 4.25 MWh | 5.05 MWh | 0.89 |
| **Neural network (16, 8)** | **3.26 MWh** | **3.74 MWh** | **0.94** |

Network scores are the average of three training runs with different random seeds.

## Key findings

### 1. Firing temperature drives output, and it hides the effect of the weather

Across all readings, ambient temperature looks unrelated to energy (r = -0.09). Within the high firing group the correlation is -0.82, and each extra degree costs about 1 MWh.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/temperature-effect-dark.png">
  <img src="figures/temperature-effect-light.png" alt="Energy against ambient temperature at low, medium and high firing. The slope is steepest at high firing." width="100%">
</picture>

### 2. A small neural network beats a straight line, and a bigger one does not help

Six network sizes were compared on a separate validation year. Error kept falling on the training years but rose on the validation year as networks grew, which is overfitting.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/network-size-dark.png">
  <img src="figures/network-size-light.png" alt="Training error keeps falling as networks grow, while validation error rises after the chosen size." width="100%">
</picture>

### 3. The network learned an interaction that lasso cannot represent

Lasso predicts the same loss per degree at every firing level. The network predicts a much steeper loss at high firing, which matches the data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/what-if-dark.png">
  <img src="figures/what-if-light.png" alt="Predicted energy as the air warms. Lasso draws parallel lines. The neural network draws a steeper line at high firing." width="100%">
</picture>

### 4. Clustering finds structure, not relevance

k-means was run on all 31 combinations of the five inputs. Clusters from firing temperature alone explained 82% of the variation in energy, and adding other inputs made that worse.

## Approach

```mermaid
flowchart LR
    A["Five yearly files<br>36,733 readings"] --> B["Clean and<br>check ranges"]
    B --> C["Leave out columns<br>that leak the answer"]
    C --> D["Split by year"]
    D --> E["k-means<br>operating levels"]
    D --> F["Lasso"]
    D --> G["Neural network"]
    F --> H["Test once on<br>2014 and 2015"]
    G --> H
```

1. **Cleaning:** combined five yearly files, removed 7 repeated log entries, and checked every column against physical limits or the published range.
2. **Avoiding leakage:** left out compressor and exhaust pressure. They track energy almost perfectly (r = 0.99 and 0.96) because they are results of the same hour of operation.
3. **Splitting by year:** train on 2011 and 2012, tune on 2013, test on 2014 and 2015.
4. **Modeling:** k-means for operating levels, lasso for a readable linear model, then a neural network for curves and interactions.
5. **Error analysis:** checked errors by firing level and by year.

## Limitations

- **The turbine changed.** It produced more energy for the same inputs in 2014 and 2015, so the network predicts about 2.6 MWh too low on average. The files have no dates, so the cause cannot be traced.
- **Firing temperature is treated as planned.** This makes the model a "what if" tool, not a pure forecast.
- **One turbine at 75% to 100% load.** Results should not be expected to carry over to other machines.

## Data

[Gas Turbine CO and NOx Emission Data Set](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set), UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The five original files are included unchanged in [`data/`](data/).

> Kaya, H., Tufekci, P., and Uzun, E. (2019). Predicting CO and NOx emissions from gas turbines: novel data and a benchmark PEMS. *Turkish Journal of Electrical Engineering and Computer Sciences*, 27, 4783-4796. https://doi.org/10.3906/elk-1807-87

The full reference list is at the end of the notebook.
