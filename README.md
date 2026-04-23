# Breast Cancer Dataset Kubeflow Pipeline

An end-to-end ML pipeline for breast cancer classification built on Kubeflow Pipelines, featuring metaheuristic hyperparameter optimization and automated experiment tracking.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Kubeflow](https://img.shields.io/badge/Kubeflow-2.3.0-orange)
![Kubernetes](https://img.shields.io/badge/Kubernetes-1.31.0-blue)
![KFP SDK](https://img.shields.io/badge/KFP%20SDK-2.5.0-green)

---

## Overview

An end-to-end ML pipeline that classifies breast cancer tumors as malignant or benign using the [Breast Cancer Wisconsin Dataset](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). It runs on a local Kubernetes cluster via Minikube and is orchestrated through Kubeflow Pipelines.

The pipeline supports three classifiers (SVM, Random Forest and Neural Network) each paired with a metaheuristic optimizer (Genetic Algorithm, Particle Swarm Optimization). A parameterized v4 consolidates all variants into a single configurable pipeline runnable without modifying any code.

---

## Pipeline Architecture

```
data-ingestion
    └── output_data
            └── data-preprocessing (StandardScaler, optional feature selection)
                    ├── train_data
                    │       └── train-model (SVM+GA / RF / NN+PSO)
                    │               ├── trained_model
                    │               └── training_metrics
                    └── test_data
                            └── evaluate-model
                                    ├── evaluation_metrics (accuracy, precision, recall, F1, AUC-ROC)
                                    └── confusion_matrix_plot
```

Each component runs in an isolated `python:3.10` container. Artifacts are stored in MinIO and metadata is tracked in MySQL, both managed by Kubeflow.

---

## Pipeline Versions

| Version | File | Description |
|---------|------|-------------|
| v1 | `svm_ga_baseline_pipeline.yaml` | SVM with Genetic Algorithm hyperparameter optimization |
| v2 | `rf_baseline_pipeline.yaml` | Random Forest baseline |
| v3 | `nn_pso_baseline_pipeline.yaml` | Neural Network with Particle Swarm Optimization |
| v4 | `parameterized_pipeline.yaml` | Unified parameterized pipeline supporting all model and optimizer combinations |

---

## Runtime Parameters (v4)

| Parameter | Type | Default | Options |
|-----------|------|---------|---------|
| `dataset_source` | string | `sklearn` | `sklearn`, `csv` |
| `test_size` | float | `0.2` | any float between 0 and 1 |
| `random_seed` | int | `42` | any integer |
| `apply_feature_selection` | bool | `False` | `True`, `False` |
| `n_features` | int | `20` | any integer |
| `ga_population_size` | int | `20` | any integer |
| `ga_generations` | int | `10` | any integer |

---

## Optimizers

**GA (Genetic Algorithm):** optimizes SVM's `C` and `gamma` on a log scale using selection, crossover and mutation over a configurable population across multiple generations.

**PSO (Particle Swarm Optimization):** optimizes Neural Network hidden layer sizes, `alpha` and `learning_rate_init` by simulating particles moving through the hyperparameter space toward the global best configuration.

---

## Results

| Run | Model | Optimizer | Accuracy | AUC-ROC | F1 | Recall | Precision |
|-----|-------|-----------|----------|---------|----|--------|-----------|
| v1 | SVM | GA | 0.9825 | 0.9960 | 0.9861 | 0.9861 | 0.9861 |
| v2 | Random Forest | None | 0.9561 | 0.9912 | 0.9655 | 0.9722 | 0.9589 |
| v3 | Neural Network | PSO | 0.9298 | 0.9828 | 0.9429 | 0.9167 | 0.9706 |
| v4 | SVM | GA | 0.9825 | 0.9960 | 0.9861 | 0.9861 | 0.9861 |

SVM optimized with Genetic Algorithm achieved the best performance across all runs.

---

## Stack

- **Orchestration:** Kubeflow Pipelines v2.3.0
- **Cluster:** Minikube (Kubernetes v1.31.0)
- **SDK:** KFP v2.5.0
- **Artifact Store:** MinIO
- **Metadata Store:** MySQL
- **ML:** scikit-learn, DEAP, numpy, pandas, matplotlib, seaborn

---

## Project Structure

```
Breast-Cancer-Dataset-Kubeflow-Pipeline/
├── components/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train_svm_ga.py
│   ├── train_random_forest.py
│   ├── train_neural_network_pso.py
│   └── evaluate_model.py
├── compiled_pipelines/
│   ├── svm_ga_baseline_pipeline.yaml
│   ├── rf_baseline_pipeline.yaml
│   ├── nn_pso_baseline_pipeline.yaml
│   └── parameterized_pipeline.yaml
├── pipelines/
│   ├── pipeline_v1_svm_ga_baseline.py
│   ├── pipeline_v2_rf_baseline.py
│   ├── pipeline_v3_nn_pso_baseline.py
│   └── pipeline_v4_parameterized.py
├── data/
├── outputs/
├── compile_all_pipelines.py
├── analyze_results.py
├── reproducibility_pipelines.py
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites

- Docker Desktop
- Minikube
- kubectl
- Python 3.10+

### 1. Start the cluster

```bash
minikube start --driver=docker --cpus=4 --memory=7168 --disk-size=50g
```

### 2. Deploy Kubeflow Pipelines

```bash
export PIPELINE_VERSION=2.3.0
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
```

### 3. Fix metadata service connection

```bash
kubectl set env deployment/metadata-writer -n kubeflow METADATA_GRPC_SERVICE_HOST=metadata-envoy-service METADATA_GRPC_SERVICE_PORT=9090
kubectl set env deployment/ml-pipeline-ui -n kubeflow METADATA_GRPC_SERVICE_HOST=metadata-envoy-service METADATA_GRPC_SERVICE_PORT=9090
```

### 4. Access the dashboard

```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
```

Open `http://localhost:8080`.

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Compile pipelines

```bash
python compile_all_pipelines.py
```

Upload any YAML from `compiled_pipelines/` via the Kubeflow dashboard and create a run.

---

## Stopping and Resuming

```bash
# Stop (preserves all pipeline runs and artifacts)
minikube stop

# Resume
minikube start
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80
kubectl port-forward -n kubeflow svc/metadata-grpc-service 8081:8080
```