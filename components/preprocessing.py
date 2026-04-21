"""
Data Preprocessing Component
Performs train-test split, feature scaling, and optional feature selection
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Metrics


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["pandas==2.0.3", "scikit-learn==1.3.2", "numpy==1.24.3"]
)
def data_preprocessing(
    input_data: Input[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset],
    preprocessing_metrics: Output[Metrics],
    test_size: float = 0.2,
    random_seed: int = 42,
    apply_feature_selection: bool = False,
    n_features: int = 20
) -> None:
    """
    Preprocesses data: train-test split, scaling, optional feature selection
    
    Args:
        input_data: Input dataset
        train_data: Output training dataset
        test_data: Output test dataset
        preprocessing_metrics: Metrics about preprocessing
        test_size: Proportion of data for testing
        random_seed: Random seed for reproducibility
        apply_feature_selection: Whether to apply feature selection
        n_features: Number of features to select (if feature selection is enabled)
    """
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    import json
    
    print("=" * 60)
    print("DATA PREPROCESSING COMPONENT")
    print("=" * 60)
    
    # Load data
    print(f"Loading data from: {input_data.path}")
    df = pd.read_csv(input_data.path)
    print(f"Loaded dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    original_features = X.shape[1]
    feature_names = list(X.columns)
    
    print(f"Original features: {original_features}")
    print(f"Samples: {X.shape[0]}")
    
    # Train-test split
    print(f"\nPerforming train-test split (test_size={test_size}, random_seed={random_seed})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Feature Selection (optional)
    selected_features = feature_names
    if apply_feature_selection and n_features < original_features:
        print(f"\nApplying feature selection: SelectKBest (k={n_features})...")
        selector = SelectKBest(score_func=f_classif, k=n_features)
        X_train = selector.fit_transform(X_train, y_train)
        X_test = selector.transform(X_test)
        
        # Get selected feature names
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        print(f"Selected features: {selected_features[:5]}... (showing first 5)")
        print(f"Feature scores (top 5): {sorted(selector.scores_, reverse=True)[:5]}")
    
    # Standardization
    print("\nApplying StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Feature means (train): {X_train_scaled.mean(axis=0)[:3]}")
    print(f"Feature stds (train): {X_train_scaled.std(axis=0)[:3]}")
    
    # Create DataFrames
    if isinstance(X_train_scaled, np.ndarray):
        train_df = pd.DataFrame(X_train_scaled, columns=selected_features)
        test_df = pd.DataFrame(X_test_scaled, columns=selected_features)
    else:
        train_df = pd.DataFrame(X_train_scaled.toarray(), columns=selected_features)
        test_df = pd.DataFrame(X_test_scaled.toarray(), columns=selected_features)
    
    train_df['target'] = y_train.values
    test_df['target'] = y_test.values
    
    # Save processed datasets
    print(f"\nSaving training data to: {train_data.path}")
    train_df.to_csv(train_data.path, index=False)
    
    print(f"Saving test data to: {test_data.path}")
    test_df.to_csv(test_data.path, index=False)
    
    # Log preprocessing metrics
    metrics_dict = {
        "original_features": original_features,
        "selected_features": len(selected_features),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "test_size": test_size,
        "random_seed": random_seed,
        "feature_selection_applied": apply_feature_selection
    }
    
    preprocessing_metrics.log_metric("original_features", original_features)
    preprocessing_metrics.log_metric("selected_features", len(selected_features))
    preprocessing_metrics.log_metric("train_samples", len(train_df))
    preprocessing_metrics.log_metric("test_samples", len(test_df))
    
    print("\n--- Preprocessing Summary ---")
    print(json.dumps(metrics_dict, indent=2))
    print("=" * 60)