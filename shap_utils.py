import shap
import pandas as pd
import numpy as np


def explain_prediction(model, input_df, reference):

    feature_names = reference["feature_names"]

    categorical_cols = reference["categorical_cols"]

    category_maps = reference["category_maps"]

    background = reference["background"]

    encoded = input_df[feature_names].copy()

    for col in categorical_cols:

        encoded[col] = encoded[col].map(category_maps[col])

        if encoded[col].isna().any():
            raise ValueError(f"Invalid category in {col}")

    encoded = encoded.astype(float)


    def predict_default(data):

        df = pd.DataFrame(
            data,
            columns=feature_names
        )

        for col in categorical_cols:

            reverse_map = {
                value: key
                for key, value in category_maps[col].items()
            }

            df[col] = df[col].map(reverse_map)

        return model.predict_proba(df)[:, 1]


    explainer = shap.KernelExplainer(
        predict_default,
        background
    )

    shap_values = explainer.shap_values(
        encoded,
        nsamples=256,
        l1_reg=0.0
    )

    results = []

    for feature, value in zip(
        feature_names, shap_values[0]
    ):

        results.append({

            "feature": feature,

            "shap_value": float(value),

            "impact": (
                "Increases Risk" if value > 0
                else "Decreases Risk" if value < 0
                else "No Impact"
            )

        })

    results.sort(
        key=lambda x: abs(x["shap_value"]),
        reverse=True
    )

    return {
        "base_probability": float(explainer.expected_value),
        "feature_contributions": results
    }