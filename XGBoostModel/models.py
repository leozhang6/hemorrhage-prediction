"""
XGBoost Models for Hemorrhage Prediction
Three models with progressively increasing feature complexity
"""

import xgboost as xgb
import pandas as pd
import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    auc, roc_curve, precision_recall_curve, confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score
)


class HemorrhageXGBoostModel:
    """Base class for hemorrhage prediction models"""
    
    def __init__(self, model_num: int, feature_names: List[str]):
        """
        Initialize XGBoost model.
        
        Args:
            model_num: Model identifier (1, 2, or 3)
            feature_names: List of feature names for this model
        """
        self.model_num = model_num
        self.feature_names = feature_names
        self.model = None
        self.best_score = None
        self.history = {}
        
        # Model parameters
        self.params = {
            'objective': 'binary:logistic',
            'eval_metric': ['auc', 'error'],
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0,
            'lambda': 1.0,
            'alpha': 0.0,
            'random_state': 41,
            'n_jobs': -1,
        }
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame, y_val: pd.Series,
              num_rounds: int = 100, verbose: bool = True) -> dict:
        """
        Train XGBoost model with validation.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            num_rounds: Number of boosting rounds
            verbose: Print training progress
            
        Returns:
            Dictionary with training history
        """
        # Create DMatrix objects
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        # Store datasets for later metric calculation
        self.X_train_val = X_train
        self.y_train_val = y_train
        self.X_val_val = X_val
        self.y_val_val = y_val
        
        # Train with early stopping
        evals = [(dtrain, 'train'), (dval, 'eval')]
        evals_result = {}
        
        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=num_rounds,
            evals=evals,
            evals_result=evals_result,
            early_stopping_rounds=20,
            verbose_eval=10 if verbose else False,
        )
        
        # Store evaluation results for plotting
        self.evals_result = evals_result
        
        print(f"✓ Model {self.model_num} training complete")
        print(f"  Best iteration: {self.model.best_iteration}")
        print(f"  Best score: {self.model.best_score:.4f}")
        
        return self.history
    
    def predict(self, X: pd.DataFrame, proba: bool = True, threshold: float = 0.3) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features for prediction
            proba: Return probabilities (True) or binary predictions (False)
            threshold: Decision threshold for binary predictions (default 0.5)
            
        Returns:
            Predictions or probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        dtest = xgb.DMatrix(X)
        preds = self.model.predict(dtest)
        
        if not proba:
            preds = (preds > threshold).astype(int)
        
        return preds
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series,
                 dataset_name: str = "Test") -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels
            dataset_name: Name of dataset for reporting
            
        Returns:
            Dictionary with metrics
        """
        # Get predictions and probabilities
        y_proba = self.predict(X_test, proba=True)
        y_pred = self.predict(X_test, proba=False)
        
        # DEBUG: Check probability distribution
        print(f"\n--- DEBUG Model {self.model_num} ---")
        print(f"Prob range: [{y_proba.min():.4f}, {y_proba.max():.4f}] (mean: {y_proba.mean():.4f})")
        print(f"Predicted 1s: {(y_pred == 1).sum()} / {len(y_pred)}")
        print(f"Actual 1s: {(y_test == 1).sum()} / {len(y_test)}")
        print(f"--- End DEBUG ---")
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        # Calculate PR-AUC (Area Under Precision-Recall Curve)
        pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)
        auprc = auc(pr_recall, pr_precision)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': roc_auc,
            'auprc': auprc,
            'fpr': fpr,
            'tpr': tpr,
            'pr_precision': pr_precision,
            'pr_recall': pr_recall,
        }
        
        # Print results
        print(f"\n{'='*50}")
        print(f"Model {self.model_num} - {dataset_name} Set Performance")
        print(f"{'='*50}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print(f"PR-AUC:    {auprc:.4f}")
        print(f"{'='*50}")
        
        return metrics
    
    def plot_training_curves(self, output_dir: str = "training_outputs") -> None:
        """Plot ROC curve and accuracy learning curve using stored evaluation results"""
        if self.model is None:
            print(f"Model {self.model_num} not trained yet")
            return
        
        if not hasattr(self, 'evals_result') or not self.evals_result:
            print(f"  ⚠️ No evaluation results for Model {self.model_num}")
            return
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Get best iteration
        best_iter = self.model.best_iteration
        dtrain = xgb.DMatrix(self.X_train_val, label=self.y_train_val)
        dval = xgb.DMatrix(self.X_val_val, label=self.y_val_val)
        
        # ROC Curve at best iteration
        y_train_proba = self.model.predict(dtrain, iteration_range=(0, best_iter + 1))
        y_val_proba = self.model.predict(dval, iteration_range=(0, best_iter + 1))
        
        train_fpr, train_tpr, _ = roc_curve(self.y_train_val, y_train_proba)
        val_fpr, val_tpr, _ = roc_curve(self.y_val_val, y_val_proba)
        
        train_auc_final = auc(train_fpr, train_tpr)
        val_auc_final = auc(val_fpr, val_tpr)
        
        # Calculate recall at each iteration (better metric for imbalanced data)
        train_recalls = []
        val_recalls = []
        
        for iteration in range(best_iter + 1):
            # Get predictions at this iteration using threshold 0.3
            y_train_proba_iter = self.model.predict(dtrain, iteration_range=(0, iteration + 1))
            y_val_proba_iter = self.model.predict(dval, iteration_range=(0, iteration + 1))
            
            y_train_pred = (y_train_proba_iter > 0.3).astype(int)
            y_val_pred = (y_val_proba_iter > 0.3).astype(int)
            
            train_recall = recall_score(self.y_train_val, y_train_pred, zero_division=0)
            val_recall = recall_score(self.y_val_val, y_val_pred, zero_division=0)
            
            train_recalls.append(train_recall)
            val_recalls.append(val_recall)
        
        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # ROC Curve
        axes[0].plot(train_fpr, train_tpr, label=f'Train (AUC={train_auc_final:.4f})', linewidth=2)
        axes[0].plot(val_fpr, val_tpr, label=f'Val (AUC={val_auc_final:.4f})', linewidth=2)
        axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title(f'Model {self.model_num} - ROC Curve')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Recall Learning Curve
        if train_recalls and val_recalls:
            iterations = list(range(len(train_recalls)))
            axes[1].plot(iterations, train_recalls, label='Train', linewidth=2, color='#1f77b4')
            axes[1].plot(iterations, val_recalls, label='Val', linewidth=2, color='#ff7f0e')
            axes[1].axvline(x=best_iter, color='green', linestyle='--', alpha=0.5, label=f'Best ({best_iter})')
            axes[1].set_xlabel('Boosting Epoch')
            axes[1].set_ylabel('Recall (% of Hemorrhages Caught)')
            axes[1].set_title(f'Model {self.model_num} - Recall by Epoch')
            axes[1].set_ylim([0, 1])
            axes[1].legend()
            axes[1].grid(alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'No recall data available', ha='center', va='center')
        
        plt.tight_layout()
        filepath = f"{output_dir}/model_{self.model_num}_curves.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Curves saved to {filepath}")
        plt.close()
    
    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """
        Get feature importance rankings using multiple criteria.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances from different metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        # Extract importance using different metrics
        importance_weight = self.model.get_score(importance_type='weight')  # Count of splits
        importance_gain = self.model.get_score(importance_type='gain')      # Average gain when used
        importance_cover = self.model.get_score(importance_type='cover')    # Average coverage when used
        
        # Get all unique feature names across all metrics
        all_features = set(importance_weight.keys()) | set(importance_gain.keys()) | set(importance_cover.keys())
        
        # Create combined DataFrame with all metrics
        importance_df = pd.DataFrame({
            'feature_name': list(all_features),
            'weight': [importance_weight.get(f, 0) for f in all_features],
            'gain': [importance_gain.get(f, 0) for f in all_features],
            'cover': [importance_cover.get(f, 0) for f in all_features],
        })
        
        # Calculate normalized scores (0-100 scale) for easier comparison
        for col in ['weight', 'gain', 'cover']:
            max_val = importance_df[col].max()
            if max_val > 0:
                importance_df[f'{col}_norm'] = (importance_df[col] / max_val * 100).round(2)
            else:
                importance_df[f'{col}_norm'] = 0
        
        # Calculate combined score (average of normalized metrics)
        importance_df['combined_score'] = importance_df[['weight_norm', 'gain_norm', 'cover_norm']].mean(axis=1)
        
        # Sort by combined score
        importance_df = importance_df.sort_values('combined_score', ascending=False).head(top_n)
        
        print(f"\nFeature Importance for Model {self.model_num} (Top {top_n}):")
        print("\n📊 Multiple Importance Metrics:")
        print(importance_df[['feature_name', 'weight', 'gain', 'cover', 'combined_score']].to_string(index=False))
        
        return importance_df
    
    def analyze_shap(self, X_test: pd.DataFrame, top_n: int = 15, output_dir: str = "training_outputs") -> pd.DataFrame:
        """
        Analyze feature importance using SHAP (SHapley Additive exPlanations).
        Provides model-agnostic explanation of feature contributions.
        
        Args:
            X_test: Test data for SHAP analysis
            top_n: Number of top features to show
            output_dir: Directory to save SHAP plots
            
        Returns:
            DataFrame with SHAP-based feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        print(f"\n🔍 SHAP Analysis for Model {self.model_num}...")
        
        try:
            # Sample data if too large (SHAP can be slow on huge datasets)
            sample_size = min(1000, len(X_test))
            X_sample = X_test.sample(n=sample_size, random_state=42)
            print(f"  Computing SHAP values for {len(X_sample)} samples...")
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X_sample)
            
            # Handle both binary and multi-class output
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class for binary classification
            
            # Calculate mean absolute SHAP values for each feature
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
            shap_importance_df = pd.DataFrame({
                'feature_name': X_test.columns,
                'shap_importance': mean_abs_shap
            })
            
            shap_importance_df = shap_importance_df.sort_values('shap_importance', ascending=False)
            
            print(f"\n📊 Top {top_n} Features by SHAP Importance:")
            print(shap_importance_df.head(top_n)[['feature_name', 'shap_importance']].to_string(index=False))
            
            # Create SHAP visualizations
            fig = plt.figure(figsize=(14, 10))
            
            # Summary plot (bar chart)
            plt.subplot(2, 1, 1)
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            plt.title(f"SHAP Feature Importance - Model {self.model_num}", fontsize=12, fontweight='bold')
            
            # Summary plot (scatter/violin)
            plt.subplot(2, 1, 2)
            shap.summary_plot(shap_values, X_sample, show=False)
            plt.title(f"SHAP Values Distribution - Model {self.model_num}", fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            output_path = f"{output_dir}/model_{self.model_num}_shap.png"
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            print(f"  ✓ SHAP visualizations saved to {output_path}")
            plt.close()
            
            return shap_importance_df.head(top_n)
            
        except Exception as e:
            print(f"  ⚠️  Error computing SHAP values: {e}")
            return pd.DataFrame()
    
    def save_model(self, filepath: str) -> None:
        """Save trained model to disk"""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        self.model.save_model(filepath)
        print(f"✓ Model {self.model_num} saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load model from disk"""
        self.model = xgb.Booster()
        self.model.load_model(filepath)
        print(f"✓ Model {self.model_num} loaded from {filepath}")


class Model1(HemorrhageXGBoostModel):
    """
    Model 1: Patient Status + Vital Signs
    Features: 4 + 7 = 11 total
    """
    def __init__(self, feature_names: List[str]):
        super().__init__(model_num=1, feature_names=feature_names)


class Model2(HemorrhageXGBoostModel):
    """
    Model 2: Model 1 + GCS + CBC
    Features: 11 + 3 + 4 = 18 total
    """
    def __init__(self, feature_names: List[str]):
        super().__init__(model_num=2, feature_names=feature_names)


class Model3(HemorrhageXGBoostModel):
    """
    Model 3: Model 2 + Chemistry + Coagulation + Urine Output
    Features: 18 + 5 + 3 + 1 = 27 total
    """
    def __init__(self, feature_names: List[str]):
        super().__init__(model_num=3, feature_names=feature_names)


class Model4(HemorrhageXGBoostModel):
    """
    Model 4: Model 3 + ClinicalBERT Embeddings
    Features: 27 + 30 clinical embeddings = 57 total
    Uses ClinicalBERT embeddings from physician notes for NLP signal
    """
    def __init__(self, feature_names: List[str]):
        super().__init__(model_num=4, feature_names=feature_names)


class ModelEnsemble:
    """Manage all models for training and evaluation"""
    
    def __init__(self):
        self.models = {}
    
    def add_model(self, model: HemorrhageXGBoostModel, model_num: int) -> None:
        """Add model to ensemble"""
        self.models[model_num] = model
    
    def train_all(self, feature_sets: dict, X_train: pd.DataFrame, 
                  y_train: pd.Series, X_val: pd.DataFrame, 
                  y_val: pd.Series, num_rounds: int = 100) -> None:
        """
        Train all models with their respective features.
        
        Args:
            feature_sets: Dict mapping model_num to feature names
            X_train: Full training feature set
            y_train: Training labels
            X_val: Full validation feature set
            y_val: Validation labels
            num_rounds: XGBoost boosting rounds
        """
        for model_num, model in sorted(self.models.items()):
            print(f"\n{'='*50}")
            print(f"Training Model {model_num}")
            print(f"Features: {len(feature_sets[model_num])}")
            print(f"{'='*50}")
            
            X_train_subset = X_train[feature_sets[model_num]]
            X_val_subset = X_val[feature_sets[model_num]]
            
            model.train(X_train_subset, y_train, X_val_subset, y_val, num_rounds)
    
    def evaluate_all(self, feature_sets: dict, X_test: pd.DataFrame,
                     y_test: pd.Series) -> dict:
        """
        Evaluate all models on test set.
        
        Args:
            feature_sets: Dict mapping model_num to feature names
            X_test: Full test feature set
            y_test: Test labels
            
        Returns:
            Dictionary with results for all models
        """
        results = {}
        
        for model_num, model in sorted(self.models.items()):
            X_test_subset = X_test[feature_sets[model_num]]
            metrics = model.evaluate(X_test_subset, y_test, "Test")
            results[model_num] = metrics
        
        return results
    
    def save_all(self, output_dir: str = "models") -> None:
        """Save all models to disk"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for model_num, model in self.models.items():
            model.save_model(f"{output_dir}/model_{model_num}.bin")
    
    def plot_all_curves(self, output_dir: str = "training_outputs") -> None:
        """Plot training curves for all models"""
        for model_num in sorted(self.models.keys()):
            self.models[model_num].plot_training_curves(output_dir)
