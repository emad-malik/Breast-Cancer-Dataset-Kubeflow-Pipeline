"""
Data Ingestion Component
Loads the Breast Cancer Wisconsin dataset and saves it as a CSV artifact
"""

from kfp import dsl
from kfp.dsl import Output, Dataset


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["pandas==2.0.3", "scikit-learn==1.3.2"]
)
def data_ingestion(
    output_data: Output[Dataset],
    dataset_source: str = "sklearn"  # "sklearn" or "csv"
) -> None:
    """
    Loads the Breast Cancer Wisconsin dataset
    
    Args:
        output_data: Output dataset artifact
        dataset_source: Source of dataset ("sklearn" built-in or "csv" file)
    """
    import pandas as pd
    from sklearn.datasets import load_breast_cancer
    import os
    
    print("=" * 60)
    print("DATA INGESTION COMPONENT")
    print("=" * 60)
    
    if dataset_source == "sklearn":
        # Load from sklearn
        print("Loading Breast Cancer Wisconsin dataset from sklearn...")
        data = load_breast_cancer()
        
        # Create DataFrame
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        
        print(f"Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
        print(f"Target distribution:\n{df['target'].value_counts()}")
        
    else:
        # Load from CSV (if you downloaded from Kaggle)
        print("Loading dataset from CSV file...")
        # This path would need to be adjusted based on your setup
        df = pd.read_csv("/data/breast-cancer-wisconsin.csv")
        
        # Map diagnosis to binary target
        if 'diagnosis' in df.columns:
            df['target'] = df['diagnosis'].map({'M': 1, 'B': 0})
            df = df.drop(['diagnosis', 'id'], axis=1, errors='ignore')
    
    # Save dataset
    print(f"Saving dataset to: {output_data.path}")
    df.to_csv(output_data.path, index=False)
    
    # Print summary statistics
    print("\n--- Dataset Summary ---")
    print(f"Shape: {df.shape}")
    print(f"Features: {list(df.columns[:5])}... (showing first 5)")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Target classes: {df['target'].unique()}")
    print("=" * 60)