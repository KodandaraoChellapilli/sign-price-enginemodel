# Sign Price Engine Model

A regression notebook that predicts the price of a custom sign from its size, type, material, complexity, lighting, installation and quantity. It covers feature engineering, outlier removal, model comparison and a reusable prediction function.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

## Important: the data is synthetic

The notebook **generates its own dataset**: 2,000 rows created with `numpy` from hand-written pricing rules (material and sign-type multipliers, lighting and installation surcharges). The model therefore learns those rules back. The scores below show that the pipeline works, not how well it would predict real quotes. To use this on real pricing, replace the generated data with historical quotes.

## Pipeline

1. Generate the data (seed 42): width, height, area, sign type (banner, channel letter, monument, vinyl), material (PVC, aluminum, acrylic), complexity, lighting, installation, quantity.
2. Clean it: drop tiny areas and non-positive prices, then remove price-per-area outliers within each material.
3. One-hot encode the categorical columns.
4. Split 80/20 and compare models with 5-split `ShuffleSplit` cross-validation and grid search.
5. Train the final model and save it as `sign_price_model.pickle` with `columns.json`, which lists the feature order.
6. `predict_price(model, width, height, sign_type, material, complexity, lighting, installation, quantity)` builds the input row and returns a price.

## Results (from the notebook outputs)

| Model | Best cross-validated R² |
|---|---|
| Linear regression | 0.785 |
| Decision tree | 0.895 |
| Random forest | 0.948 |

Final random forest (50 trees, max depth 10): R² 0.990 on training data and **0.958 on the held-out test set**.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook signpriceengine.ipynb
```

Running the notebook writes `sign_price_model.pickle` and `columns.json` to the working directory.
