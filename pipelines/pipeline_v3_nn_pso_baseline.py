"""
Pipeline Version 3: Baseline Neural Network + PSO Pipeline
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
from train_neural_network_pso import train_neural_network_pso
from evaluate_model import evaluate_model


@dsl.pipeline(
    name='breast-cancer-nn-pso-baseline',
    description='Baseline pipeline: Neural Network with PSO optimization'
)
def nn_pso_baseline_pipeline(
    dataset_source: str = "sklearn",
    test_size: float = 0.2,
    random_seed: int = 42,
    pso_swarm_size: int = 10,
    pso_max_iterations: int = 15
):
    """
    Baseline Neural Network + PSO Pipeline
    
    Args:
        dataset_source: Source of dataset
        test_size: Test set proportion
        random_seed: Random seed
        pso_swarm_size: PSO swarm size
        pso_max_iterations: PSO max iterations
    """
    
    # Step 1: Data Ingestion
    data_ingestion_task = data_ingestion(
        dataset_source=dataset_source
    )
    
    # Step 2: Data Preprocessing
    preprocessing_task = data_preprocessing(
        input_data=data_ingestion_task.outputs['output_data'],
        test_size=test_size,
        random_seed=random_seed,
        apply_feature_selection=False,
        n_features=20
    )
    
    # Step 3: Model Training (NN + PSO)
    training_task = train_neural_network_pso(
        train_data=preprocessing_task.outputs['train_data'],
        pso_swarm_size=pso_swarm_size,
        pso_max_iterations=pso_max_iterations,
        random_seed=random_seed
    )
    
    # Step 4: Model Evaluation
    evaluation_task = evaluate_model(
        test_data=preprocessing_task.outputs['test_data'],
        trained_model=training_task.outputs['trained_model'],
        model_type="neural_network_pso"
    )


if __name__ == '__main__':
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=nn_pso_baseline_pipeline,
        package_path='nn_pso_baseline_pipeline.yaml'
    )
    print("Pipeline compiled successfully: nn_pso_baseline_pipeline.yaml")