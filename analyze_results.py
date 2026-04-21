"""
Results Analysis and Visualization Script
Analyzes pipeline results and creates comparison tables and plots
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os


def create_sample_results_template():
    """
    Creates a template CSV file for recording results from Kubeflow runs
    """
    
    # Sample data structure
    results_template = {
        'run_id': ['run_001', 'run_002', 'run_003'],
        'pipeline_version': ['v1_svm_ga', 'v2_rf', 'v3_nn_pso'],
        'model_type': ['SVM_GA', 'RandomForest', 'NeuralNetwork_PSO'],
        'random_seed': [42, 42, 42],
        'test_size': [0.2, 0.2, 0.2],
        'accuracy': [0.965, 0.972, 0.958],
        'precision': [0.950, 0.965, 0.945],
        'recall': [0.980, 0.975, 0.970],
        'f1_score': [0.965, 0.970, 0.957],
        'auc_roc': [0.975, 0.980, 0.968],
        'execution_time_seconds': [180, 240, 360]
    }
    
    df = pd.DataFrame(results_template)
    
    os.makedirs('results', exist_ok=True)
    output_file = 'results/results_template.csv'
    df.to_csv(output_file, index=False)
    
    print(f"✓ Created results template: {output_file}")
    print("\nInstructions:")
    print("1. Copy this template")
    print("2. Fill in actual results from your Kubeflow runs")
    print("3. Run analyze_results() function with your data file")
    
    return df


def analyze_results(results_file='results/results_template.csv'):
    """
    Analyzes pipeline results and creates visualizations
    """
    
    print("=" * 60)
    print("RESULTS ANALYSIS")
    print("=" * 60)
    
    # Load results
    if not os.path.exists(results_file):
        print(f"Results file not found: {results_file}")
        print("Creating template...")
        df = create_sample_results_template()
    else:
        df = pd.read_csv(results_file)
    
    print(f"\nLoaded {len(df)} experiment results")
    
    # Summary statistics by model type
    print("\n--- Model Performance Summary ---")
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
    
    summary = df.groupby('model_type')[metrics].agg(['mean', 'std', 'min', 'max'])
    print(summary)
    
    # Create visualizations
    output_dir = 'results/visualizations'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Model Comparison Bar Chart
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    for idx, metric in enumerate(metrics):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        model_means = df.groupby('model_type')[metric].mean().sort_values(ascending=False)
        model_stds = df.groupby('model_type')[metric].std()
        
        bars = ax.bar(range(len(model_means)), model_means.values, 
                      yerr=model_stds.values, capsize=5,
                      color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_xticks(range(len(model_means)))
        ax.set_xticklabels(model_means.index, rotation=45, ha='right')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_ylim([0.9, 1.0])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, model_means.values)):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Remove empty subplot
    fig.delaxes(axes[1, 2])
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved plot: {plot_file}")
    plt.close()
    
    # 2. Execution Time Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if 'execution_time_seconds' in df.columns:
        execution_times = df.groupby('model_type')['execution_time_seconds'].mean() / 60  # Convert to minutes
        
        bars = ax.barh(range(len(execution_times)), execution_times.values,
                       color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_yticks(range(len(execution_times)))
        ax.set_yticklabels(execution_times.index)
        ax.set_xlabel('Execution Time (minutes)')
        ax.set_title('Average Pipeline Execution Time', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, execution_times.values)):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:.1f} min', va='center', fontsize=10)
        
        plt.tight_layout()
        time_plot = os.path.join(output_dir, 'execution_time_comparison.png')
        plt.savefig(time_plot, dpi=150, bbox_inches='tight')
        print(f"✓ Saved plot: {time_plot}")
        plt.close()
    
    # 3. Reproducibility Analysis (if multiple seeds present)
    if df['random_seed'].nunique() > 1:
        print("\n--- Reproducibility Analysis ---")
        
        for model in df['model_type'].unique():
            model_data = df[df['model_type'] == model]
            
            print(f"\n{model}:")
            for metric in metrics:
                values = model_data[metric].values
                if len(values) > 1:
                    mean = np.mean(values)
                    std = np.std(values)
                    cv = (std / mean) * 100  # Coefficient of variation
                    
                    print(f"  {metric:12s}: μ={mean:.4f}, σ={std:.4f}, CV={cv:.2f}%")
    
    # 4. Performance vs Execution Time Trade-off
    if 'execution_time_seconds' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for model in df['model_type'].unique():
            model_data = df[df['model_type'] == model]
            ax.scatter(model_data['execution_time_seconds'] / 60, 
                      model_data['f1_score'],
                      s=100, alpha=0.6, label=model)
        
        ax.set_xlabel('Execution Time (minutes)')
        ax.set_ylabel('F1-Score')
        ax.set_title('Performance vs Execution Time Trade-off', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        tradeoff_plot = os.path.join(output_dir, 'performance_vs_time.png')
        plt.savefig(tradeoff_plot, dpi=150, bbox_inches='tight')
        print(f"✓ Saved plot: {tradeoff_plot}")
        plt.close()
    
    # 5. Create LaTeX table for report
    latex_table = summary.to_latex(float_format="%.4f")
    latex_file = os.path.join('results', 'summary_table.tex')
    with open(latex_file, 'w') as f:
        f.write(latex_table)
    print(f"\n✓ Saved LaTeX table: {latex_file}")
    
    # 6. Create markdown table for report
    md_table = summary.to_markdown()
    md_file = os.path.join('results', 'summary_table.md')
    with open(md_file, 'w') as f:
        f.write("# Model Performance Summary\n\n")
        f.write(md_table)
    print(f"✓ Saved Markdown table: {md_file}")
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Results saved in: {output_dir}")


def generate_report_skeleton():
    """
    Generates a skeleton report structure in Markdown
    """
    
    report = """# MLOps Assignment 3 - Report
## Breast Cancer Classification with Kubeflow Pipelines

**Student Name:** [Your Name]  
**Student ID:** i222072  
**Course:** MLOps (BS DS)  
**Date:** [Date]

---

## 1. Introduction

### 1.1 Objective
This assignment investigates the impact of pipeline automation on machine learning workflow reproducibility, scalability, and performance using Kubeflow Pipelines.

### 1.2 Dataset
- **Name:** Breast Cancer Wisconsin Dataset
- **Source:** sklearn.datasets / Kaggle
- **Samples:** 569
- **Features:** 30 numerical features
- **Target:** Binary classification (Malignant/Benign)
- **Class Distribution:** [Fill in distribution]

---

## 2. Pipeline Design

### 2.1 Architecture Overview
[Insert pipeline architecture diagram]

The pipeline consists of four main components:

1. **Data Ingestion Component**
   - Loads the Breast Cancer Wisconsin dataset
   - Outputs: Raw dataset artifact

2. **Data Preprocessing Component**
   - Train-test split
   - Feature scaling (StandardScaler)
   - Optional feature selection
   - Outputs: Training and test datasets

3. **Model Training Component**
   - Three variants implemented:
     - SVM + Genetic Algorithm (GA)
     - Random Forest + Feature Selection
     - Neural Network + Particle Swarm Optimization (PSO)
   - Outputs: Trained model artifact

4. **Model Evaluation Component**
   - Calculates metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC
   - Generates confusion matrix visualization
   - Outputs: Metrics artifact

### 2.2 Data Flow
[Describe how data flows through the pipeline]

### 2.3 Pipeline Versions
- **Version 1:** Baseline SVM + GA pipeline
- **Version 2:** Baseline Random Forest pipeline
- **Version 3:** Baseline Neural Network + PSO pipeline
- **Version 4:** Parameterized universal pipeline

---

## 3. Experimental Design

### 3.1 Model Configurations

#### 3.1.1 SVM + Genetic Algorithm
- **Optimization Target:** C and gamma hyperparameters
- **GA Configuration:**
  - Population Size: 20
  - Generations: 10
  - Crossover Probability: 0.7
  - Mutation Probability: 0.2

#### 3.1.2 Random Forest + Feature Selection
- **Feature Selection:** SelectKBest (k=15)
- **Hyperparameters:**
  - n_estimators: 100
  - max_depth: 10
  - min_samples_split: 2

#### 3.1.3 Neural Network + PSO
- **Optimization Target:** Hidden layer size, learning rate, L2 penalty
- **PSO Configuration:**
  - Swarm Size: 10
  - Max Iterations: 15

### 3.2 Baseline Experiments
[Describe baseline experiment setup]

### 3.3 Parameterized Experiments
[Describe different parameter configurations tested]

### 3.4 Reproducibility Testing
- **Seed Variation:** Tested with seeds [42, 123, 456, 789, 999]
- **Split Variation:** Tested with test sizes [0.2, 0.25, 0.3]

---

## 4. Results

### 4.1 Model Performance Comparison

[Insert table from results/summary_table.md]

### 4.2 Confusion Matrices

[Insert confusion matrix visualizations]

### 4.3 Feature Importance Analysis

[For Random Forest - insert feature importance plot/table]

### 4.4 Optimization Convergence

[For GA and PSO - describe convergence behavior if logged]

---

## 5. Analysis

### 5.1 Pipeline Optimization Impact

**Preprocessing Techniques:**
- [Analyze impact of feature selection]
- [Compare different scaling methods if tested]

**Feature Selection Methods:**
- [Analyze SelectKBest results]
- [Impact on model performance and training time]

### 5.2 Reproducibility Study

**Seed Variation Analysis:**
- [Present statistics: mean, std, CV for each model]
- [Discuss which model is most/least reproducible]

**Data Split Impact:**
- [Analyze how test_size affects performance]
- [Discuss trade-offs]

**Conclusion:**
- [State whether pipelines are deterministic]
- [Identify sources of variation]

### 5.3 Scalability Insights

**Parallel Execution:**
- [Describe concurrent pipeline runs]
- [Resource utilization observations]

**Execution Time:**
- [Compare training times across models]
- [Performance vs time trade-offs]

---

## 6. Pipeline Automation Benefits

### 6.1 Reproducibility
- [How automation improves reproducibility]
- [Version control and tracking benefits]

### 6.2 Scalability
- [How Kubeflow enables scaling]
- [Resource management advantages]

### 6.3 Experiment Tracking
- [Benefits of artifact management]
- [Metrics tracking and comparison]

---

## 7. Observations & Insights

### 7.1 Key Findings
1. [Finding 1]
2. [Finding 2]
3. [Finding 3]

### 7.2 Challenges Encountered
- [Technical challenges]
- [Solutions implemented]

### 7.3 Lessons Learned
- [Lessons about MLOps]
- [Insights about pipeline design]

---

## 8. Conclusion

[Summarize the assignment]
[Restate key findings]
[Future improvements]

---

## 9. References

1. Kubeflow Documentation: https://www.kubeflow.org/docs/
2. Breast Cancer Wisconsin Dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
3. [Additional references]

---

## Appendices

### Appendix A: Pipeline YAML Files
[Reference to pipeline code]

### Appendix B: Component Code
[Reference to component implementations]

### Appendix C: Experiment Logs
[Key experiment outputs]
"""
    
    os.makedirs('report', exist_ok=True)
    report_file = 'report/assignment_report_skeleton.md'
    
    with open(report_file, 'w') as f:
        f.write(report)
    
    print(f"✓ Created report skeleton: {report_file}")
    print("\nNext steps:")
    print("1. Fill in the sections with your actual results")
    print("2. Add visualizations from results/visualizations/")
    print("3. Convert to PDF using pandoc or a similar tool")


if __name__ == '__main__':
    print("=" * 60)
    print("RESULTS ANALYSIS TOOLKIT")
    print("=" * 60)
    
    # Create results template
    create_sample_results_template()
    
    # Generate report skeleton
    generate_report_skeleton()
    
    # Analyze results (will use template if actual results not available)
    analyze_results()
    
    print("\n" + "=" * 60)
    print("READY FOR ANALYSIS")
    print("=" * 60)
    print("\nTo analyze your actual results:")
    print("1. Fill in results/results_template.csv with data from Kubeflow")
    print("2. Run: python scripts/analyze_results.py")
    print("3. Check results/visualizations/ for plots")
    print("4. Use report/assignment_report_skeleton.md as template")