"""
Reproducibility Experiment Runner
Runs pipelines with different seeds and test splits to analyze stability
"""

import os
import json
from datetime import datetime


def generate_reproducibility_configs():
    """
    Generate configurations for reproducibility testing
    Tests with different random seeds and test splits
    """
    
    # Different random seeds for testing reproducibility
    seeds = [42, 123, 456, 789, 999]
    
    # Different train-test splits
    test_splits = [0.2, 0.25, 0.3]
    
    configs = []
    
    # Experiment 1: Different seeds with same split
    print("=" * 60)
    print("REPRODUCIBILITY EXPERIMENT CONFIGURATIONS")
    print("=" * 60)
    
    print("\n--- Experiment 1: Seed Variation (test_size=0.2) ---")
    for seed in seeds:
        config = {
            "experiment_type": "seed_variation",
            "model_type": "svm_ga",  # You'll run this for all 3 models
            "test_size": 0.2,
            "random_seed": seed,
            "description": f"Seed {seed}, Split 0.2"
        }
        configs.append(config)
        print(f"  Config: seed={seed}, test_size=0.2")
    
    # Experiment 2: Different splits with same seed
    print("\n--- Experiment 2: Split Variation (seed=42) ---")
    for split in test_splits:
        config = {
            "experiment_type": "split_variation",
            "model_type": "svm_ga",
            "test_size": split,
            "random_seed": 42,
            "description": f"Seed 42, Split {split}"
        }
        configs.append(config)
        print(f"  Config: seed=42, test_size={split}")
    
    # Save configurations
    output_dir = 'experiment_configs'
    os.makedirs(output_dir, exist_ok=True)
    
    config_file = os.path.join(output_dir, 'reproducibility_configs.json')
    with open(config_file, 'w') as f:
        json.dump(configs, f, indent=2)
    
    print(f"\n✓ Saved {len(configs)} configurations to: {config_file}")
    
    # Generate instructions
    instructions_file = os.path.join(output_dir, 'REPRODUCIBILITY_INSTRUCTIONS.md')
    
    instructions = """# Reproducibility Experiment Instructions

## Overview
Test pipeline stability and reproducibility by running the same pipeline with:
1. Different random seeds (same data split)
2. Different train-test splits (same seed)

## Configurations Generated
- **Seed Variation**: 5 runs with seeds [42, 123, 456, 789, 999] and test_size=0.2
- **Split Variation**: 3 runs with test_sizes [0.2, 0.25, 0.3] and seed=42

## How to Run in Kubeflow

### Step 1: Upload Pipeline
1. Go to Kubeflow UI: http://localhost:8080
2. Navigate to "Pipelines" → "Upload Pipeline"
3. Upload: `compiled_pipelines/parameterized_pipeline.yaml`

### Step 2: Run Seed Variation Experiments
For each seed in [42, 123, 456, 789, 999]:
1. Click "Create Run"
2. Select the parameterized pipeline
3. Set parameters:
   - `model_type`: "svm_ga" (or "random_forest", "neural_network")
   - `test_size`: 0.2
   - `random_seed`: [use different seed each time]
4. Name the run: "SVM_GA_Seed_{seed}"
5. Click "Start"

### Step 3: Run Split Variation Experiments
For each split in [0.2, 0.25, 0.3]:
1. Click "Create Run"
2. Set parameters:
   - `model_type`: "svm_ga"
   - `test_size`: [use different split each time]
   - `random_seed`: 42
3. Name the run: "SVM_GA_Split_{split}"
4. Click "Start"

### Step 4: Repeat for Other Models
Repeat Steps 2-3 for:
- `model_type`: "random_forest"
- `model_type`: "neural_network"

## Expected Results

### Seed Variation Analysis
- **High Reproducibility**: Metrics should be very similar across different seeds
- **Low Variance**: Standard deviation of accuracy/F1 should be < 0.02
- **Metric to Track**: Calculate mean and std for: Accuracy, Precision, Recall, F1

### Split Variation Analysis
- **Expected Behavior**: Performance should be relatively stable
- **Trend**: Slightly better performance with more training data (smaller test_size)
- **Acceptable Range**: Accuracy variation within 0.03-0.05

## Results Collection

After all runs complete:

1. **Export Metrics**: In Kubeflow UI, go to each run and note:
   - Accuracy
   - Precision
   - Recall
   - F1-Score
   - Execution Time

2. **Create Comparison Table**:
   ```
   | Experiment    | Seed | Split | Accuracy | Precision | Recall | F1    |
   |---------------|------|-------|----------|-----------|--------|-------|
   | Seed_Var_1    | 42   | 0.2   | 0.9649   | 0.9500    | 0.9800 | 0.9648|
   | Seed_Var_2    | 123  | 0.2   | 0.9649   | 0.9510    | 0.9790 | 0.9648|
   | ...           | ...  | ...   | ...      | ...       | ...    | ...   |
   ```

3. **Calculate Statistics**:
   - Mean accuracy across seeds
   - Standard deviation
   - Coefficient of variation (CV = std/mean)

## Analysis Questions to Answer in Report

1. **Reproducibility**:
   - How consistent are results across different seeds?
   - Which model shows highest/lowest variance?

2. **Data Split Impact**:
   - How does test_size affect performance?
   - Is there a trade-off between training data and evaluation reliability?

3. **Pipeline Determinism**:
   - Are results exactly reproducible with same seed?
   - What factors might cause variation?

4. **Model Comparison**:
   - Which model is most stable?
   - Which is most sensitive to data configuration?
"""
    
    with open(instructions_file, 'w') as f:
        f.write(instructions)
    
    print(f"✓ Saved instructions to: {instructions_file}")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("1. Review the configurations in: experiment_configs/reproducibility_configs.json")
    print("2. Follow instructions in: experiment_configs/REPRODUCIBILITY_INSTRUCTIONS.md")
    print("3. Run experiments in Kubeflow UI")
    print("4. Collect and analyze results")
    
    return configs


if __name__ == '__main__':
    configs = generate_reproducibility_configs()
    print(f"\n✓ Generated {len(configs)} experiment configurations")