"""
SVM + Genetic Algorithm (GA) Training Component
Uses GA to optimize SVM hyperparameters (C and gamma)
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics
import json


@dsl.component(
    base_image="python:3.10",
    packages_to_install=[
        "pandas==2.0.3", 
        "scikit-learn==1.3.2", 
        "numpy==1.24.3",
        "deap==1.4.1",
        "joblib==1.3.2"
    ]
)
def train_svm_ga(
    train_data: Input[Dataset],
    trained_model: Output[Model],
    training_metrics: Output[Metrics],
    ga_population_size: int = 20,
    ga_generations: int = 10,
    ga_crossover_prob: float = 0.7,
    ga_mutation_prob: float = 0.2,
    random_seed: int = 42
) -> None:
    """
    Trains SVM with Genetic Algorithm optimization
    
    Args:
        train_data: Training dataset
        trained_model: Output trained model
        training_metrics: Training metrics
        ga_population_size: GA population size
        ga_generations: Number of GA generations
        ga_crossover_prob: Crossover probability
        ga_mutation_prob: Mutation probability
        random_seed: Random seed
    """
    import pandas as pd
    import numpy as np
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from deap import base, creator, tools, algorithms
    import random
    import joblib
    
    print("=" * 60)
    print("SVM + GENETIC ALGORITHM TRAINING")
    print("=" * 60)
    
    # Set random seeds
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Load training data
    print(f"Loading training data from: {train_data.path}")
    train_df = pd.read_csv(train_data.path)
    
    X_train = train_df.drop('target', axis=1).values
    y_train = train_df['target'].values
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    
    # Define GA fitness function
    def evaluate_svm(individual):
        """
        Fitness function for GA
        individual[0] = C (log scale: 10^x where x in [-3, 3])
        individual[1] = gamma (log scale: 10^x where x in [-4, 0])
        """
        C = 10 ** individual[0]
        gamma = 10 ** individual[1]
        
        # Create SVM with these hyperparameters
        svm = SVC(C=C, gamma=gamma, kernel='rbf', random_state=random_seed)
        
        # 3-fold cross-validation score
        scores = cross_val_score(svm, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
        
        return (scores.mean(),)  # DEAP requires tuple
    
    # Setup DEAP
    print("\n--- Setting up Genetic Algorithm ---")
    
    # Create fitness and individual classes
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    # Gene generators
    # C: log scale from 10^-3 to 10^3
    toolbox.register("attr_C", random.uniform, -3, 3)
    # gamma: log scale from 10^-4 to 10^0
    toolbox.register("attr_gamma", random.uniform, -4, 0)
    
    # Individual and population
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     (toolbox.attr_C, toolbox.attr_gamma), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    
    # Genetic operators
    toolbox.register("evaluate", evaluate_svm)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.5, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Create initial population
    print(f"Population size: {ga_population_size}")
    print(f"Generations: {ga_generations}")
    
    population = toolbox.population(n=ga_population_size)
    
    # Run GA
    print("\n--- Running Genetic Algorithm ---")
    
    # Statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    stats.register("min", np.min)
    
    # Execute GA
    population, logbook = algorithms.eaSimple(
        population, toolbox,
        cxpb=ga_crossover_prob,
        mutpb=ga_mutation_prob,
        ngen=ga_generations,
        stats=stats,
        verbose=True
    )
    
    # Get best individual
    best_individual = tools.selBest(population, k=1)[0]
    best_C = 10 ** best_individual[0]
    best_gamma = 10 ** best_individual[1]
    best_fitness = best_individual.fitness.values[0]
    
    print("\n--- GA Optimization Results ---")
    print(f"Best C: {best_C:.6f}")
    print(f"Best gamma: {best_gamma:.6f}")
    print(f"Best CV accuracy: {best_fitness:.4f}")
    
    # Train final model with best hyperparameters
    print("\n--- Training Final SVM Model ---")
    final_model = SVC(C=best_C, gamma=best_gamma, kernel='rbf', random_state=random_seed)
    final_model.fit(X_train, y_train)
    
    # Calculate training accuracy
    train_accuracy = final_model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f}")
    
    # Save model
    print(f"\nSaving model to: {trained_model.path}")
    joblib.dump(final_model, trained_model.path)
    
    # Log metrics
    training_metrics.log_metric("best_C", float(best_C))
    training_metrics.log_metric("best_gamma", float(best_gamma))
    training_metrics.log_metric("cv_accuracy", float(best_fitness))
    training_metrics.log_metric("train_accuracy", float(train_accuracy))
    training_metrics.log_metric("ga_generations", ga_generations)
    training_metrics.log_metric("ga_population_size", ga_population_size)
    
    # Save training info as metadata
    model_metadata = {
        "model_type": "SVM_GA",
        "best_C": float(best_C),
        "best_gamma": float(best_gamma),
        "cv_accuracy": float(best_fitness),
        "train_accuracy": float(train_accuracy),
        "ga_config": {
            "population_size": ga_population_size,
            "generations": ga_generations,
            "crossover_prob": ga_crossover_prob,
            "mutation_prob": ga_mutation_prob
        }
    }
    
    trained_model.metadata["hyperparameters"] = model_metadata
    
    print("\n--- Training Summary ---")
    print(json.dumps(model_metadata, indent=2))
    print("=" * 60)