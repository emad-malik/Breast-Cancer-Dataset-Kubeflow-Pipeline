"""
Model Evaluation Component
Evaluates trained model on test set and generates metrics + visualizations
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics, Artifact


@dsl.component(
    base_image="python:3.10",
    packages_to_install=[
        "pandas==2.0.3", 
        "scikit-learn==1.3.2", 
        "numpy==1.24.3",
        "matplotlib==3.7.2",
        "seaborn==0.12.2",
        "joblib==1.3.2"
    ]
)
def evaluate_model(
    test_data: Input[Dataset],
    trained_model: Input[Model],
    evaluation_metrics: Output[Metrics],
    confusion_matrix_plot: Output[Artifact],
    model_type: str = "generic"
) -> None:
    """
    Evaluates model and generates metrics + visualizations
    
    Args:
        test_data: Test dataset
        trained_model: Trained model
        evaluation_metrics: Output metrics
        confusion_matrix_plot: Confusion matrix visualization
        model_type: Type of model for proper handling
    """
    import pandas as pd
    import numpy as np
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report, roc_auc_score, roc_curve
    )
    import matplotlib.pyplot as plt
    import seaborn as sns
    import joblib
    import json
    
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load test data
    print(f"Loading test data from: {test_data.path}")
    test_df = pd.read_csv(test_data.path)
    
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target'].values
    
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Features: {X_test.shape[1]}")
    
    # Load model
    print(f"Loading model from: {trained_model.path}")
    
    # Handle different model types
    if model_type == "random_forest":
        # RF model is saved as dict with model and feature info
        model_data = joblib.load(trained_model.path)
        model = model_data['model']
        selected_features = model_data.get('selected_features', list(X_test.columns))
        
        # If feature selection was used, select same features from test data
        if model_data.get('feature_selection_applied', False):
            X_test = X_test[selected_features]
    else:
        # SVM and NN models are saved directly
        model = joblib.load(trained_model.path)
    
    X_test_array = X_test.values if hasattr(X_test, 'values') else X_test
    
    # Make predictions
    print("\n--- Making Predictions ---")
    y_pred = model.predict(X_test_array)
    
    # Calculate metrics
    print("\n--- Calculating Metrics ---")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    
    # Try to get probability predictions for AUC
    try:
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test_array)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_pred_proba = model.decision_function(X_test_array)
        else:
            y_pred_proba = y_pred
        
        auc_score = roc_auc_score(y_test, y_pred_proba)
    except Exception as e:
        print(f"Could not calculate AUC: {e}")
        auc_score = 0.0
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc_score:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))
    
    # Create confusion matrix visualization
    print("\n--- Creating Visualizations ---")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    axes[0].set_title(f'Confusion Matrix - {model_type}', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    # Metrics Bar Chart
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    metrics_values = [accuracy, precision, recall, f1, auc_score]
    
    bars = axes[1].bar(metrics_names, metrics_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    axes[1].set_ylim([0, 1.1])
    axes[1].set_ylabel('Score')
    axes[1].set_title(f'Performance Metrics - {model_type}', fontsize=14, fontweight='bold')
    axes[1].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = confusion_matrix_plot.path + ".png"
    print(f"Saving confusion matrix plot to: {plot_path}")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Log metrics to Kubeflow
    evaluation_metrics.log_metric("accuracy", float(accuracy))
    evaluation_metrics.log_metric("precision", float(precision))
    evaluation_metrics.log_metric("recall", float(recall))
    evaluation_metrics.log_metric("f1_score", float(f1))
    evaluation_metrics.log_metric("auc_roc", float(auc_score))
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    evaluation_metrics.log_metric("true_positives", int(tp))
    evaluation_metrics.log_metric("true_negatives", int(tn))
    evaluation_metrics.log_metric("false_positives", int(fp))
    evaluation_metrics.log_metric("false_negatives", int(fn))
    evaluation_metrics.log_metric("specificity", float(specificity))
    
    # Create evaluation summary
    eval_summary = {
        "model_type": model_type,
        "test_samples": len(y_test),
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "auc_roc": float(auc_score),
            "specificity": float(specificity)
        },
        "confusion_matrix": {
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn)
        }
    }
    
    print("\n--- Evaluation Summary ---")
    print(json.dumps(eval_summary, indent=2))
    print("=" * 60)