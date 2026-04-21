"""
Random Forest + Feature Selection Training Component
Uses SelectKBest for feature selection and trains Random Forest
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics


@dsl.component(
    base_image="python:3.10",
    packages_to_install=[
        "pandas==2.0.3", 
        "scikit-learn==1.3.2", 
        "numpy==1.24.3",
        "joblib==1.3.2"
    ]
)
def train_random_forest(
    train_data: Input[Dataset],
    trained_model: Output[Model],
    training_metrics: Output[Metrics],
    n_estimators: int = 100,
    max_depth: int = 10,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    apply_feature_selection: bool = True,
    n_features_to_select: int = 15,
    random_seed: int = 42
) -> None:
    """
    Trains Random Forest with optional feature selection
    
    Args:
        train_data: Training dataset
        trained_model: Output trained model
        training_metrics: Training metrics
        n_estimators: Number of trees
        max_depth: Maximum tree depth
        min_samples_split: Minimum samples to split
        min_samples_leaf: Minimum samples in leaf
        apply_feature_selection: Whether to apply feature selection
        n_features_to_select: Number of features to select
        random_seed: Random seed
    """
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.model_selection import cross_val_score
    import joblib
    import json
    
    print("=" * 60)
    print("RANDOM FOREST + FEATURE SELECTION TRAINING")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load training data
    print(f"Loading training data from: {train_data.path}")
    train_df = pd.read_csv(train_data.path)
    
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target'].values
    feature_names = list(X_train.columns)
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Original features: {X_train.shape[1]}")
    
    # Feature Selection
    selected_features = feature_names
    feature_scores = None
    
    if apply_feature_selection:
        print(f"\n--- Applying Feature Selection (SelectKBest, k={n_features_to_select}) ---")
        
        selector = SelectKBest(score_func=f_classif, k=n_features_to_select)
        X_train_selected = selector.fit_transform(X_train, y_train)
        
        # Get selected feature names and scores
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        feature_scores = selector.scores_
        
        print(f"Selected {len(selected_features)} features")
        print(f"Top 5 features by score:")
        
        # Sort features by score
        feature_score_pairs = list(zip(feature_names, feature_scores))
        feature_score_pairs.sort(key=lambda x: x[1], reverse=True)
        
        for i, (feat, score) in enumerate(feature_score_pairs[:5]):
            print(f"  {i+1}. {feat}: {score:.2f}")
        
        X_train = X_train_selected
    else:
        X_train = X_train.values
        print("Feature selection disabled - using all features")
    
    # Train Random Forest
    print(f"\n--- Training Random Forest ---")
    print(f"Hyperparameters:")
    print(f"  n_estimators: {n_estimators}")
    print(f"  max_depth: {max_depth}")
    print(f"  min_samples_split: {min_samples_split}")
    print(f"  min_samples_leaf: {min_samples_leaf}")
    
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_seed,
        n_jobs=-1
    )
    
    # Cross-validation
    print("\nPerforming 5-fold cross-validation...")
    cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy', n_jobs=-1)
    
    print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Train final model
    print("\nTraining final model on full training set...")
    rf_model.fit(X_train, y_train)
    
    # Training accuracy
    train_accuracy = rf_model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f}")
    
    # Feature importance
    if hasattr(rf_model, 'feature_importances_'):
        feature_importance = rf_model.feature_importances_
        
        print("\nTop 5 Most Important Features:")
        importance_pairs = list(zip(selected_features, feature_importance))
        importance_pairs.sort(key=lambda x: x[1], reverse=True)
        
        for i, (feat, imp) in enumerate(importance_pairs[:5]):
            print(f"  {i+1}. {feat}: {imp:.4f}")
    
    # Save model with feature selector if used
    model_data = {
        'model': rf_model,
        'selected_features': selected_features,
        'feature_selection_applied': apply_feature_selection
    }
    
    print(f"\nSaving model to: {trained_model.path}")
    joblib.dump(model_data, trained_model.path)
    
    # Log metrics
    training_metrics.log_metric("cv_accuracy", float(cv_scores.mean()))
    training_metrics.log_metric("cv_std", float(cv_scores.std()))
    training_metrics.log_metric("train_accuracy", float(train_accuracy))
    training_metrics.log_metric("n_estimators", n_estimators)
    training_metrics.log_metric("max_depth", max_depth)
    training_metrics.log_metric("features_used", len(selected_features))
    
    # Model metadata
    model_metadata = {
        "model_type": "RandomForest_FS",
        "cv_accuracy": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "train_accuracy": float(train_accuracy),
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf
        },
        "feature_selection": {
            "applied": apply_feature_selection,
            "n_features_selected": len(selected_features),
            "selected_features": selected_features[:10]  # First 10 for brevity
        }
    }
    
    if hasattr(rf_model, 'feature_importances_'):
        top_features = importance_pairs[:5]
        model_metadata["top_5_important_features"] = [
            {"feature": feat, "importance": float(imp)} 
            for feat, imp in top_features
        ]
    
    trained_model.metadata["model_info"] = model_metadata
    
    print("\n--- Training Summary ---")
    print(json.dumps(model_metadata, indent=2))
    print("=" * 60)