"""
Compile All Pipelines
This script compiles all pipeline versions into YAML files
"""

import os
import sys

# Add the project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from kfp import compiler

# Import all pipeline functions
from pipelines.pipeline_v1_svm_ga_baseline import svm_ga_baseline_pipeline
from pipelines.pipeline_v2_rf_baseline import rf_baseline_pipeline
from pipelines.pipeline_v3_nn_pso_baseline import nn_pso_baseline_pipeline
from pipelines.pipeline_v4_parameterized import parameterized_pipeline


def compile_all_pipelines():
    """Compile all pipeline versions"""
    
    output_dir = os.path.join(project_root, 'compiled_pipelines')
    os.makedirs(output_dir, exist_ok=True)
    
    pipelines = [
        (svm_ga_baseline_pipeline, 'svm_ga_baseline_pipeline.yaml'),
        (rf_baseline_pipeline, 'rf_baseline_pipeline.yaml'),
        (nn_pso_baseline_pipeline, 'nn_pso_baseline_pipeline.yaml'),
        (parameterized_pipeline, 'parameterized_pipeline.yaml')
    ]
    
    print("=" * 60)
    print("COMPILING ALL PIPELINES")
    print("=" * 60)
    
    for pipeline_func, filename in pipelines:
        output_path = os.path.join(output_dir, filename)
        
        pipeline_name = getattr(pipeline_func, 'name', getattr(pipeline_func, '__name__', str(pipeline_func)))
        print(f"\nCompiling: {pipeline_name}")
        print(f"Output: {output_path}")
        
        try:
            compiler.Compiler().compile(
                pipeline_func=pipeline_func,
                package_path=output_path
            )
            print(f"✓ Successfully compiled: {filename}")
        except Exception as e:
            print(f"✗ Error compiling {filename}: {str(e)}")
    
    print("\n" + "=" * 60)
    print("COMPILATION COMPLETE")
    print("=" * 60)
    print(f"\nCompiled pipelines are in: {output_dir}")
    print("\nNext steps:")
    print("1. Start Kubeflow: kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80")
    print("2. Open browser: http://localhost:8080")
    print("3. Upload YAML files from compiled_pipelines/ directory")
    print("4. Create runs with different parameters")


if __name__ == '__main__':
    compile_all_pipelines()