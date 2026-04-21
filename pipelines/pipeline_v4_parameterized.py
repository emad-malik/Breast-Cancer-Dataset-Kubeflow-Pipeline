"""
Pipeline Version 4: Parameterized Universal Pipeline
This pipeline accepts model type as parameter and runs the appropriate training component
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
from train_svm_ga import train_svm_ga
from train_random_forest import train_random_forest
from train_neural_network_pso import train_neural_network_pso
from evaluate_model import evaluate_model


@dsl.pipeline(
    name='breast-cancer-parameterized-pipeline',
    description='Parameterized pipeline supporting multiple model types and configurations'
)
def parameterized_pipeline(
    # Dataset parameters
    dataset_source: str = "sklearn",
    test_size: float = 0.2,
    random_seed: int = 42,
    
    # Preprocessing parameters
    apply_preprocessing_feature_selection: bool = False,
    preprocessing_n_features: int = 20,
    
    # Model selection
    model_type: str = "svm_ga",  # Options: "svm_ga", "random_forest", "neural_network"
    
    # SVM + GA parameters
    svm_ga_population_size: int = 20,
    svm_ga_generations: int = 10,
    svm_ga_crossover_prob: float = 0.7,
    svm_ga_mutation_prob: float = 0.2,
    
    # Random Forest parameters
    rf_n_estimators: int = 100,
    rf_max_depth: int = 10,
    rf_min_samples_split: int = 2,
    rf_min_samples_leaf: int = 1,
    rf_apply_feature_selection: bool = True,
    rf_n_features_to_select: int = 15,
    
    # Neural Network + PSO parameters
    nn_pso_swarm_size: int = 10,
    nn_pso_max_iterations: int = 15
):
    """
    Universal Parameterized Pipeline
    
    This pipeline can run any of the three model types based on the model_type parameter.
    Note: In Kubeflow, you'll need to create separate pipeline runs for each model type,
    but this shows how parameters can be configured.
    """
    
    # Step 1: Data Ingestion (common for all)
    data_ingestion_task = data_ingestion(
        dataset_source=dataset_source
    )
    
    # Step 2: Data Preprocessing (common for all)
    preprocessing_task = data_preprocessing(
        input_data=data_ingestion_task.outputs['output_data'],
        test_size=test_size,
        random_seed=random_seed,
        apply_feature_selection=apply_preprocessing_feature_selection,
        n_features=preprocessing_n_features
    )
    
    # Step 3: Conditional Model Training
    # Note: Kubeflow doesn't support runtime conditionals in the same way as typical Python
    # So we'll create three separate tasks and you'll choose which pipeline to run
    
    # Option A: SVM + GA
    with dsl.Condition(model_type == "svm_ga"):
        svm_training_task = train_svm_ga(
            train_data=preprocessing_task.outputs['train_data'],
            ga_population_size=svm_ga_population_size,
            ga_generations=svm_ga_generations,
            ga_crossover_prob=svm_ga_crossover_prob,
            ga_mutation_prob=svm_ga_mutation_prob,
            random_seed=random_seed
        )
        
        svm_evaluation_task = evaluate_model(
            test_data=preprocessing_task.outputs['test_data'],
            trained_model=svm_training_task.outputs['trained_model'],
            model_type="svm_ga"
        )
    
    # Option B: Random Forest
    with dsl.Condition(model_type == "random_forest"):
        rf_training_task = train_random_forest(
            train_data=preprocessing_task.outputs['train_data'],
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_split=rf_min_samples_split,
            min_samples_leaf=rf_min_samples_leaf,
            apply_feature_selection=rf_apply_feature_selection,
            n_features_to_select=rf_n_features_to_select,
            random_seed=random_seed
        )
        
        rf_evaluation_task = evaluate_model(
            test_data=preprocessing_task.outputs['test_data'],
            trained_model=rf_training_task.outputs['trained_model'],
            model_type="random_forest"
        )
    
    # Option C: Neural Network + PSO
    with dsl.Condition(model_type == "neural_network"):
        nn_training_task = train_neural_network_pso(
            train_data=preprocessing_task.outputs['train_data'],
            pso_swarm_size=nn_pso_swarm_size,
            pso_max_iterations=nn_pso_max_iterations,
            random_seed=random_seed
        )
        
        nn_evaluation_task = evaluate_model(
            test_data=preprocessing_task.outputs['test_data'],
            trained_model=nn_training_task.outputs['trained_model'],
            model_type="neural_network_pso"
        )


if __name__ == '__main__':
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=parameterized_pipeline,
        package_path='parameterized_pipeline.yaml'
    )
    print("Pipeline compiled successfully: parameterized_pipeline.yaml")
    print("\nTo run this pipeline:")
    print("1. Upload parameterized_pipeline.yaml to Kubeflow UI")
    print("2. Create a run and specify parameters")
    print("3. Set 'model_type' to one of: svm_ga, random_forest, neural_network")
    print("4. Adjust other parameters as needed")