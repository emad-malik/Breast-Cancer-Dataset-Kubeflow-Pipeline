"""
Pipeline Version 1: Baseline SVM + GA Pipeline
This is the baseline pipeline for SVM with Genetic Algorithm optimization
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
from evaluate_model import evaluate_model


@dsl.pipeline(
    name='breast-cancer-svm-ga-baseline',
    description='Baseline pipeline: SVM with Genetic Algorithm optimization'
)
def svm_ga_baseline_pipeline(
    dataset_source: str = "sklearn",
    test_size: float = 0.2,
    random_seed: int = 42,
    ga_population_size: int = 20,
    ga_generations: int = 10
):
    """
    Baseline SVM+GA Pipeline
    
    Args:
        dataset_source: Source of dataset ("sklearn" or "csv")
        test_size: Test set proportion
        random_seed: Random seed for reproducibility
        ga_population_size: GA population size
        ga_generations: GA number of generations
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
        apply_feature_selection=False,  # No feature selection for baseline
        n_features=20
    )
    
    # Step 3: Model Training (SVM + GA)
    training_task = train_svm_ga(
        train_data=preprocessing_task.outputs['train_data'],
        ga_population_size=ga_population_size,
        ga_generations=ga_generations,
        ga_crossover_prob=0.7,
        ga_mutation_prob=0.2,
        random_seed=random_seed
    )
    
    # Step 4: Model Evaluation
    evaluation_task = evaluate_model(
        test_data=preprocessing_task.outputs['test_data'],
        trained_model=training_task.outputs['trained_model'],
        model_type="svm_ga"
    )


if __name__ == '__main__':
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=svm_ga_baseline_pipeline,
        package_path='svm_ga_baseline_pipeline.yaml'
    )
    print("Pipeline compiled successfully: svm_ga_baseline_pipeline.yaml")