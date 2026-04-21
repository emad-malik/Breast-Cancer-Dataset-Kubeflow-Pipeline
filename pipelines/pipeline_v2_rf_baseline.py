"""
Pipeline Version 2: Baseline Random Forest + Feature Selection Pipeline
"""

from kfp import dsl
from kfp import compiler
import sys
import os

# Add components directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'components'))

# Import components
from data_ingestion import data_ingestion
from preprocessing import data_preprocessing
from train_random_forest import train_random_forest
from evaluate_model import evaluate_model


@dsl.pipeline(
    name='breast-cancer-rf-feature-selection-baseline',
    description='Baseline pipeline: Random Forest with Feature Selection'
)
def rf_baseline_pipeline(
    dataset_source: str = "sklearn",
    test_size: float = 0.2,
    random_seed: int = 42,
    n_estimators: int = 100,
    max_depth: int = 10,
    apply_feature_selection: bool = True,
    n_features_to_select: int = 15
):
    """
    Baseline Random Forest Pipeline with Feature Selection
    
    Args:
        dataset_source: Source of dataset
        test_size: Test set proportion
        random_seed: Random seed
        n_estimators: Number of trees in forest
        max_depth: Maximum depth of trees
        apply_feature_selection: Apply feature selection
        n_features_to_select: Number of features to select
    """
    
    # Step 1: Data Ingestion
    data_ingestion_task = data_ingestion(
        dataset_source=dataset_source
    )
    
    # Step 2: Data Preprocessing (no feature selection here - done in training)
    preprocessing_task = data_preprocessing(
        input_data=data_ingestion_task.outputs['output_data'],
        test_size=test_size,
        random_seed=random_seed,
        apply_feature_selection=False,
        n_features=20
    )
    
    # Step 3: Model Training (RF + Feature Selection)
    training_task = train_random_forest(
        train_data=preprocessing_task.outputs['train_data'],
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=2,
        min_samples_leaf=1,
        apply_feature_selection=apply_feature_selection,
        n_features_to_select=n_features_to_select,
        random_seed=random_seed
    )
    
    # Step 4: Model Evaluation
    evaluation_task = evaluate_model(
        test_data=preprocessing_task.outputs['test_data'],
        trained_model=training_task.outputs['trained_model'],
        model_type="random_forest"
    )


if __name__ == '__main__':
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=rf_baseline_pipeline,
        package_path='rf_baseline_pipeline.yaml'
    )
    print("Pipeline compiled successfully: rf_baseline_pipeline.yaml")