# Breast Cancer Classification with Kubeflow Pipelines

This project demonstrates the use of Kubeflow Pipelines for an automated end-to-end Machine Learning workflow. The pipelines tackle the classification of the Breast Cancer Wisconsin dataset using different machine learning models and optimization techniques.

## Project Structure

- `components/`: Contains individual Kubeflow components used in the pipelines:
  - `data_ingestion.py`: Loads the raw dataset.
  - `preprocessing.py`: Handles data splitting, scaling, and feature selection.
  - `train_svm_ga.py`: Trains an SVM model optimized using a Genetic Algorithm (GA).
  - `train_random_forest.py`: Trains a Random Forest classifier.
  - `train_neural_network_pso.py`: Trains a Neural Network optimized using Particle Swarm Optimization (PSO).
  - `evaluate_model.py`: Evaluates the model and generates performance metrics/visualizations.
- `pipelines/`: Contains the pipeline definitions (built with Kubeflow DSL):
  - `pipeline_v1_svm_ga_baseline.py`
  - `pipeline_v2_rf_baseline.py`
  - `pipeline_v3_nn_pso_baseline.py`
  - `pipeline_v4_parameterized.py`
- `compile_all_pipelines.py`: Script to compile the Python pipeline definitions into YAML format.
- `reproducibility_pipelines.py`: Script to generate configuration files for reproducibility experiments.
- `analyze_results.py`: Utility script to help aggregate metrics, generate visualizations, and scaffold the final assignment report.
- `requirements.txt`: Python dependencies required to run the code.

## Prerequisites

1. **Python Environment**: Ensure you have a working Python environment (Python 3.8+ recommended).
2. **Install Dependencies**: Run the following command to install required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. **Kubeflow**: You must have access to a running Kubeflow cluster (e.g., Minikube). 

## Step-by-Step Execution Guide

### Step 1: Compile the Pipelines

Before running anything in Kubeflow, you need to compile the Python DSL pipeline code into YAML definitions.

```bash
python compile_all_pipelines.py
```

This will create a `compiled_pipelines/` directory containing the `.yaml` versions of your pipelines:
- `svm_ga_baseline_pipeline.yaml`
- `rf_baseline_pipeline.yaml`
- `nn_pso_baseline_pipeline.yaml`
- `parameterized_pipeline.yaml`

### Step 2: Access the Kubeflow UI

Port-forward the Kubeflow UI service to access it locally:

```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
```

Open your browser and navigate to: [http://localhost:8080](http://localhost:8080)

### Step 3: Upload and Execute Pipelines

1. In the Kubeflow UI, navigate to the **Pipelines** tab.
2. Click **Upload Pipeline** and upload one of the generated `.yaml` files from the `compiled_pipelines/` directory (e.g., `parameterized_pipeline.yaml`).
3. Click **Create Run**.
4. Fill out the necessary Run parameters (if you selected the parameterized pipeline, you can define `model_type`, `test_size`, and `random_seed`).
5. Click **Start** to execute the pipeline.

### Step 4: Monitor Pipeline Runs

- Navigate to the **Runs** tab to watch the real-time progress of your pipeline execution.
- Click on the individual components (nodes) within the directed acyclic graph (DAG) view to inspect the logs, input/output variables, and artifacts.
- The **Evaluate Model** step will output important metrics (Accuracy, Precision, Recall, F1, etc.) and confusion matrices directly into the Kubeflow UI artifacts.

## Running Reproducibility Experiments

To analyze the stability of your models across different seeds and train-test splits, run:

```bash
python reproducibility_pipelines.py
```

This generates experiment configurations and instructions in the `experiment_configs/` directory. Check `experiment_configs/REPRODUCIBILITY_INSTRUCTIONS.md` for specific steps on executing these reproducibility tests on Kubeflow.

## Result Analysis & Report Generation

Once your pipelines have finished executing:

1. Run the analysis toolkit to generate a CSV template:
   ```bash
   python analyze_results.py
   ```
2. Open `results/results_template.csv` and populate it with the metric values observed in your Kubeflow runs.
3. Run `python analyze_results.py` again. It will output summary tables, trade-off visualizations in `results/visualizations/`, and even generate a markdown skeleton for your assignment report in `report/assignment_report_skeleton.md`.