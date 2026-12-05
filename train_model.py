"""Training pipeline for the AI-Based Student Performance Prediction System.

Generates the synthetic dataset (if needed or requested), trains and compares
Linear Regression and Random Forest Regressor on a fixed train/test split,
prints actual evaluation metrics, and saves the best-performing model.
"""

from __future__ import annotations

from src.model import RANDOM_STATE, TEST_SIZE, save_model, train_and_compare_models
from src.preprocessing import DATA_PATH, MODEL_PATH, generate_synthetic_dataset, load_dataset


def main() -> None:
    print("=" * 65)
    print("SWYNEX - AI-Based Student Performance Prediction Training")
    print("=" * 65)

    # 1. Generate synthetic dataset (600 realistic records)
    print(f"\n[1/4] Generating synthetic dataset at: {DATA_PATH}")
    df = generate_synthetic_dataset(num_records=600, random_state=RANDOM_STATE, save_path=DATA_PATH)
    print(f"      Generated {len(df)} records with {df.shape[1]} columns.")

    # 2. Load and verify dataset
    print("\n[2/4] Loading and validating dataset...")
    df = load_dataset(DATA_PATH)
    print(f"      Dataset loaded successfully ({len(df)} rows).")

    # 3. Train and compare models
    print(
        f"\n[3/4] Training and comparing models "
        f"(test_size={TEST_SIZE}, random_state={RANDOM_STATE})..."
    )
    comparison = train_and_compare_models(df)

    print("\n      Model Evaluation Results (Test Set):")
    print("-" * 65)
    print(f"      {'Model':<28} {'MAE':>8} {'MSE':>9} {'RMSE':>8} {'R2':>8}")
    print("-" * 65)
    for model_name, info in comparison["results"].items():
        m = info["metrics"]
        print(
            f"      {model_name:<28} {m['MAE']:>8.4f} {m['MSE']:>9.4f} "
            f"{m['RMSE']:>8.4f} {m['R2']:>8.4f}"
        )
    print("-" * 65)

    best_name = comparison["best_model_name"]
    best_model = comparison["best_model"]
    best_metrics = comparison["results"][best_name]["metrics"]
    print(f"\n      Selected Best Model: {best_name} (Test R2 = {best_metrics['R2']:.4f})")

    # 4. Save best model using Joblib
    print(f"\n[4/4] Saving selected model to: {MODEL_PATH}")
    save_path = save_model(best_model, MODEL_PATH)
    print(f"      Model saved successfully at: {save_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
