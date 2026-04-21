"""
Neural Network + Particle Swarm Optimization (PSO) Training Component
Uses PSO to optimize NN architecture and learning rate
"""

from kfp import dsl
from kfp.dsl import Input, Output, Dataset, Model, Metrics


@dsl.component(
    base_image="python:3.10",
    packages_to_install=[
        "pandas==2.0.3", 
        "scikit-learn==1.3.2", 
        "numpy==1.24.3",
        "pyswarm==0.6",
        "joblib==1.3.2"
    ]
)
def train_neural_network_pso(
    train_data: Input[Dataset],
    trained_model: Output[Model],
    training_metrics: Output[Metrics],
    pso_swarm_size: int = 10,
    pso_max_iterations: int = 15,
    random_seed: int = 42
) -> None:
    """
    Trains Neural Network with PSO optimization
    
    PSO optimizes:
    - hidden_layer_size (10-200)
    - learning_rate_init (0.0001 - 0.1)
    - alpha (L2 penalty, 0.0001 - 0.01)
    
    Args:
        train_data: Training dataset
        trained_model: Output trained model
        training_metrics: Training metrics
        pso_swarm_size: PSO swarm size
        pso_max_iterations: PSO iterations
        random_seed: Random seed
    """
    import pandas as pd
    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import cross_val_score
    from pyswarm import pso
    import joblib
    import json
    import warnings
    warnings.filterwarnings('ignore')
    
    print("=" * 60)
    print("NEURAL NETWORK + PSO TRAINING")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(random_seed)
    
    # Load training data
    print(f"Loading training data from: {train_data.path}")
    train_df = pd.read_csv(train_data.path)
    
    X_train = train_df.drop('target', axis=1).values
    y_train = train_df['target'].values
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    
    # Define PSO objective function
    def evaluate_nn(params):
        """
        Fitness function for PSO
        params[0] = hidden_layer_size (10-200)
        params[1] = learning_rate_init (log scale: 10^x where x in [-4, -1])
        params[2] = alpha (log scale: 10^x where x in [-4, -2])
        
        Returns negative accuracy (PSO minimizes)
        """
        hidden_size = int(params[0])
        learning_rate = 10 ** params[1]
        alpha = 10 ** params[2]
        
        # Create Neural Network
        nn = MLPClassifier(
            hidden_layer_sizes=(hidden_size,),
            learning_rate_init=learning_rate,
            alpha=alpha,
            max_iter=500,
            random_state=random_seed,
            early_stopping=True,
            validation_fraction=0.1
        )
        
        try:
            # 3-fold cross-validation
            scores = cross_val_score(nn, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
            # Return negative (PSO minimizes)
            return -scores.mean()
        except Exception as e:
            print(f"Error with params {params}: {e}")
            return 0  # Worst score
    
    # PSO bounds
    print("\n--- Setting up PSO ---")
    print(f"Swarm size: {pso_swarm_size}")
    print(f"Max iterations: {pso_max_iterations}")
    print("\nParameter search space:")
    print("  hidden_layer_size: [10, 200]")
    print("  learning_rate: [0.0001, 0.1] (log scale)")
    print("  alpha (L2): [0.0001, 0.01] (log scale)")
    
    lb = [10, -4, -4]    # Lower bounds: [hidden_size, log(lr), log(alpha)]
    ub = [200, -1, -2]   # Upper bounds
    
    # Run PSO
    print("\n--- Running PSO Optimization ---")
    print("This may take several minutes...")
    
    best_params, best_fitness = pso(
        evaluate_nn,
        lb, ub,
        swarmsize=pso_swarm_size,
        maxiter=pso_max_iterations,
        debug=True
    )
    
    # Extract best hyperparameters
    best_hidden_size = int(best_params[0])
    best_learning_rate = 10 ** best_params[1]
    best_alpha = 10 ** best_params[2]
    best_cv_accuracy = -best_fitness  # Convert back to positive
    
    print("\n--- PSO Optimization Results ---")
    print(f"Best hidden_layer_size: {best_hidden_size}")
    print(f"Best learning_rate: {best_learning_rate:.6f}")
    print(f"Best alpha: {best_alpha:.6f}")
    print(f"Best CV accuracy: {best_cv_accuracy:.4f}")
    
    # Train final model with best hyperparameters
    print("\n--- Training Final Neural Network ---")
    final_model = MLPClassifier(
        hidden_layer_sizes=(best_hidden_size,),
        learning_rate_init=best_learning_rate,
        alpha=best_alpha,
        max_iter=1000,
        random_state=random_seed,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False
    )
    
    final_model.fit(X_train, y_train)
    
    # Training accuracy
    train_accuracy = final_model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Number of iterations: {final_model.n_iter_}")
    print(f"Loss: {final_model.loss_:.6f}")
    
    # Save model
    print(f"\nSaving model to: {trained_model.path}")
    joblib.dump(final_model, trained_model.path)
    
    # Log metrics
    training_metrics.log_metric("best_hidden_size", int(best_hidden_size))
    training_metrics.log_metric("best_learning_rate", float(best_learning_rate))
    training_metrics.log_metric("best_alpha", float(best_alpha))
    training_metrics.log_metric("cv_accuracy", float(best_cv_accuracy))
    training_metrics.log_metric("train_accuracy", float(train_accuracy))
    training_metrics.log_metric("n_iterations", int(final_model.n_iter_))
    training_metrics.log_metric("final_loss", float(final_model.loss_))
    
    # Model metadata
    model_metadata = {
        "model_type": "NeuralNetwork_PSO",
        "best_hidden_size": int(best_hidden_size),
        "best_learning_rate": float(best_learning_rate),
        "best_alpha": float(best_alpha),
        "cv_accuracy": float(best_cv_accuracy),
        "train_accuracy": float(train_accuracy),
        "n_iterations": int(final_model.n_iter_),
        "final_loss": float(final_model.loss_),
        "pso_config": {
            "swarm_size": pso_swarm_size,
            "max_iterations": pso_max_iterations
        }
    }
    
    trained_model.metadata["hyperparameters"] = model_metadata
    
    print("\n--- Training Summary ---")
    print(json.dumps(model_metadata, indent=2))
    print("=" * 60)