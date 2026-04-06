"""
Training Script for Hemorrhage Prediction Models
Orchestrates feature extraction, data splitting, model training, and evaluation
"""

import sys
from pathlib import Path

# Add parent directory to path to import data_processing
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from data_processing import HemorrhageCohortExtractor
from feature_extractor import FeatureExtractor
from models import Model1, Model2, Model3, Model4, ModelEnsemble


def main(hosp_dir: str = "../data/hosp", icu_dir: str = "../data/icu", output_dir: str = "training_outputs"):
    """
    Main training pipeline.
    
    Args:
        hosp_dir: Path to hospital data directory
        icu_dir: Path to ICU data directory
        output_dir: Directory to save outputs
    """
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("HEMORRHAGE PREDICTION - TRAINING PIPELINE")
    print("="*60)
    
    # =========================================================================
    # STEP 1: Extract Cohort
    # =========================================================================
    print("\nSTEP 1: Extracting hemorrhage cohort...")
    print("-" * 60)
    
    extractor = HemorrhageCohortExtractor(hosp_dir=hosp_dir, icu_dir=icu_dir)
    cohort = extractor.extract_cohort()
    
    # Save cohort
    cohort.to_csv(f"{output_dir}/cohort.csv", index=False)
    
    # =========================================================================
    # STEP 2: Extract Features
    # =========================================================================
    print("\nSTEP 2: Extracting clinical features...")
    print("-" * 60)
    
    feature_extractor = FeatureExtractor(cohort, hosp_dir=hosp_dir, icu_dir=icu_dir)
    all_features = feature_extractor.extract_all_features(hours_after_admission=24)
    
    # Save all features
    all_features.to_csv(f"{output_dir}/all_features.csv", index=False)
    
    # DEBUG: Print info about extracted features
    print("\nDEBUG: All Extracted Features")
    print("-" * 60)
    print(f"Shape: {all_features.shape[0]} rows × {all_features.shape[1]} columns")
    print("\nColumn names and non-null counts:")
    for col in all_features.columns:
        non_null = all_features[col].notna().sum()
        print(f"  {col:40s}: {non_null:6d} non-null values")
    print("-" * 60 + "\n")
    
    # =========================================================================
    # STEP 3: Handle Missing Values and Prepare Dataset
    # =========================================================================
    print("\nSTEP 3: Preparing dataset...")
    print("-" * 60)
    
    # Drop rows with missing labels
    dataset = all_features.dropna(subset=['hemorrhage_label']).copy()
    
    # For numeric features, fill missing with median
    numeric_cols = dataset.select_dtypes(include=[np.number]).columns
    
    # DEBUG: Check how many features are all NaN
    print("\nDEBUG: Feature Coverage Before Filling")
    print("-" * 60)
    nan_features = []
    for col in numeric_cols:
        if col not in ['hemorrhage_label', 'stay_id']:
            nan_count = dataset[col].isna().sum()
            non_nan_count = dataset[col].notna().sum()
            nan_pct = 100 * nan_count / len(dataset)
            if non_nan_count == 0:
                nan_features.append(col)
                print(f"  {col:40s}: 100% NaN (ALL MISSING)")
            elif nan_pct > 50:
                print(f"  {col:40s}: {nan_pct:5.1f}% NaN")
    
    if nan_features:
        print(f"\n⚠️  WARNING: {len(nan_features)} features are ALL NaN and will be removed:")
        for col in nan_features[:10]:
            print(f"     - {col}")
    print("-" * 60 + "\n")
    for col in numeric_cols:
        if col != 'hemorrhage_label' and col != 'stay_id':
            median_val = dataset[col].median()
            if pd.notna(median_val):
                dataset[col] = dataset[col].fillna(median_val)
    
    print(f"Dataset shape after cleaning: {dataset.shape}")
    print(f"Hemorrhage cases: {(dataset['hemorrhage_label'] == 1).sum()}")
    print(f"Controls: {(dataset['hemorrhage_label'] == 0).sum()}")
    
    # Feature-Label Correlation Analysis
    print("\n" + "-" * 60)
    print("Feature-Label Correlation Analysis:")
    print("-" * 60)
    numeric_features = dataset.select_dtypes(include=[np.number]).columns
    correlations = []
    for col in numeric_features:
        if col != 'hemorrhage_label' and col != 'stay_id':
            corr = dataset[col].corr(dataset['hemorrhage_label'])
            if pd.notna(corr):
                correlations.append((col, corr))
    
    if correlations:
        # Separate positive and negative correlations
        positive_corrs = [(c, v) for c, v in correlations if v > 0]
        negative_corrs = [(c, v) for c, v in correlations if v < 0]
        
        # Sort each group
        positive_corrs.sort(key=lambda x: x[1], reverse=True)
        negative_corrs.sort(key=lambda x: x[1])
        
        print(f"Top 5 POSITIVELY correlated features:")
        if positive_corrs:
            for col, corr in positive_corrs[:5]:
                print(f"  {col:40s}: {corr:+.6f}")
        else:
            print("  (None)")
        
        print(f"\nTop 5 NEGATIVELY correlated features:")
        if negative_corrs:
            for col, corr in negative_corrs[:5]:
                print(f"  {col:40s}: {corr:+.6f}")
        else:
            print("  (None)")
        
        # Check max absolute correlation
        all_abs_corrs = [abs(v) for _, v in correlations]
        max_corr = max(all_abs_corrs) if all_abs_corrs else 0
        print(f"\nMax absolute correlation: {max_corr:.6f}")
        if max_corr < 0.05:
            print("⚠️  WARNING: All features have very weak correlation (<0.05)")
            print("   This suggests features are not predictive of hemorrhage!")
    else:
        print("⚠️  ERROR: No numeric features found for correlation analysis")
    
    # =========================================================================
    # STEP 4: Split Train/Validation/Test
    # =========================================================================
    print("\nSTEP 4: Splitting dataset...")
    print("-" * 60)
    
    # Split 70/15/15 for train/val/test
    X = dataset.drop(['stay_id', 'hemorrhage_label'], axis=1)
    y = dataset['hemorrhage_label']
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=15/85, stratify=y_temp, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Save splits
    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    X_val.to_csv(f"{output_dir}/X_val.csv", index=False)
    y_val.to_csv(f"{output_dir}/y_val.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
    
    # =========================================================================
    # STEP 5: Load Clinical Embeddings for Model 4
    # =========================================================================
    print("\nSTEP 5: Loading clinical embeddings for Model 4...")
    print("-" * 60)
    
    embeddings_df = feature_extractor.load_clinical_embeddings(f"{output_dir}/clinical_embeddings.csv")
    
    # Merge embeddings into train/val/test sets
    if embeddings_df is not None:
        print("Merging embeddings into feature sets...")
        
        # Get stay_ids from the original dataset indices
        X_train['stay_id_temp'] = dataset.loc[X_train.index, 'stay_id'].values
        X_val['stay_id_temp'] = dataset.loc[X_val.index, 'stay_id'].values
        X_test['stay_id_temp'] = dataset.loc[X_test.index, 'stay_id'].values
        
        # Get embedding columns
        emb_cols = [c for c in embeddings_df.columns if 'clinical_emb' in c]
        
        # Merge embeddings for each split
        X_train = X_train.merge(embeddings_df[['stay_id'] + emb_cols], 
                               left_on='stay_id_temp', right_on='stay_id', how='left')
        X_train = X_train.drop(['stay_id_temp', 'stay_id'], axis=1)
        
        X_val = X_val.merge(embeddings_df[['stay_id'] + emb_cols], 
                           left_on='stay_id_temp', right_on='stay_id', how='left')
        X_val = X_val.drop(['stay_id_temp', 'stay_id'], axis=1)
        
        X_test = X_test.merge(embeddings_df[['stay_id'] + emb_cols], 
                             left_on='stay_id_temp', right_on='stay_id', how='left')
        X_test = X_test.drop(['stay_id_temp', 'stay_id'], axis=1)
        
        # Re-save the splits with embeddings
        X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
        X_val.to_csv(f"{output_dir}/X_val.csv", index=False)
        X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
        
        print(f"  ✓ Embeddings merged. X_train now has {X_train.shape[1]} features")
    
    # STEP 6: Define Feature Sets for Each Model
    # =========================================================================
    print("\nSTEP 6: Defining feature sets...")
    print("-" * 60)
    
    # Get feature sets for each model
    feature_sets = {}
    
    for model_num in [1, 2, 3]:
        _, model_data = feature_extractor.get_model_features(model_num)
        # Get only the features that are in our training set
        all_model_features = [f for f in model_data.columns if f in X_train.columns]
        feature_sets[model_num] = all_model_features
        print(f"Model {model_num}: {len(all_model_features)} features")
    
    # Model 4: Model 3 + Clinical Embeddings
    if embeddings_df is not None:
        _, model_4_data = feature_extractor.get_model_4_features()
        all_model_4_features = [f for f in model_4_data.columns if f in X_train.columns]
        feature_sets[4] = all_model_4_features
        print(f"Model 4: {len(all_model_4_features)} features (Model 3 + Clinical Embeddings)")
    else:
        print("⚠️  Model 4 skipped (clinical embeddings not found)")
    
    # =========================================================================
    # STEP 7: Create Models
    # =========================================================================
    print("\nSTEP 7: Creating models...")
    print("-" * 60)
    
    ensemble = ModelEnsemble()
    
    for model_num in [1, 2, 3, 4]:
        if model_num not in feature_sets:
            continue
        
        if model_num == 1:
            model = Model1(feature_sets[model_num])
        elif model_num == 2:
            model = Model2(feature_sets[model_num])
        elif model_num == 3:
            model = Model3(feature_sets[model_num])
        else:  # model_num == 4
            model = Model4(feature_sets[model_num])
        
        ensemble.add_model(model, model_num)
    
    # =========================================================================
    # STEP 8: Train All Models
    # =========================================================================
    print("\nSTEP 8: Training models...")
    print("=" * 60)
    
    ensemble.train_all(
        feature_sets=feature_sets,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        num_rounds=200
    )
    
    # =========================================================================
    # STEP 9: Evaluate All Models
    # =========================================================================
    print("\nSTEP 8: Evaluating models...")
    print("=" * 60)
    
    results = ensemble.evaluate_all(
        feature_sets=feature_sets,
        X_test=X_test,
        y_test=y_test
    )
    
    # =========================================================================
    # STEP 8b: Plot Training Curves
    # =========================================================================
    print("\nSTEP 8b: Plotting training curves...")
    print("-" * 60)
    
    ensemble.plot_all_curves(output_dir)
    
    # =========================================================================
    # STEP 9: Save Models and Results
    # =========================================================================
    print("\nSTEP 9: Saving models and results...")
    print("-" * 60)
    
    ensemble.save_all(f"{output_dir}/models")
    
    # Save results summary
    results_summary = pd.DataFrame({
        'Model': [1, 2, 3],
        'Num_Features': [len(feature_sets[i]) for i in [1, 2, 3]],
        'Accuracy': [results[i]['accuracy'] for i in [1, 2, 3]],
        'Precision': [results[i]['precision'] for i in [1, 2, 3]],
        'Recall': [results[i]['recall'] for i in [1, 2, 3]],
        'F1_Score': [results[i]['f1'] for i in [1, 2, 3]],
        'ROC_AUC': [results[i]['auc'] for i in [1, 2, 3]],
    })
    
    results_summary.to_csv(f"{output_dir}/results_summary.csv", index=False)
    print(results_summary.to_string(index=False))
    
    # =========================================================================
    # STEP 10: Feature Importance (skip Model 4 if not present)
    # =========================================================================
    print("\nSTEP 10: Analyzing feature importance...")
    print("-" * 60)
    
    for model_num in [1, 2, 3, 4]:
        if model_num in ensemble.models:
            ensemble.models[model_num].get_feature_importance(top_n=10)
    
    # =========================================================================
    # STEP 11: SHAP Analysis
    # =========================================================================
    print("\nSTEP 11: SHAP (SHapley Additive exPlanations) Analysis...")
    print("-" * 60)
    
    for model_num in [1, 2, 3, 4]:
        if model_num in ensemble.models:
            # Get the feature columns for this model
            X_test_model = X_test[ensemble.models[model_num].feature_names]
            ensemble.models[model_num].analyze_shap(X_test_model, top_n=10, output_dir=output_dir)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"\nOutputs saved to: {output_dir}/")
    print(f"  - Cohort data: cohort.csv")
    print(f"  - Features: all_features.csv")
    print(f"  - Train/Val/Test: X_*.csv, y_*.csv")
    print(f"  - Models: models/model_*.bin")
    print(f"  - Results: results_summary.csv")
    print(f"  - Training curves: model_*_curves.png")
    print(f"  - SHAP analysis: model_*_shap.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        import traceback
        traceback.print_exc()

