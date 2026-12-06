#!/usr/bin/env python3
"""
AgroVision K-Fold Cross Validation Runner
Invokes the backend K-Fold Cross Validation Suite to verify model stability across data splits.
"""
import os
import sys
import subprocess

def find_python():
    # 1. First check if current python has torch
    try:
        import torch
        return sys.executable
    except ImportError:
        pass

    # 2. Check conda environments
    conda_pythons = [
        "/home/chintu/miniconda3/envs/ml-basics/bin/python",
        "/home/chintu/miniconda3/envs/ml-ops/bin/python",
        "/home/chintu/miniconda3/envs/pytorch/bin/python"
    ]
    for cp in conda_pythons:
        if os.path.exists(cp):
            return cp

    # 3. Check local venv
    current_dir = os.path.dirname(os.path.abspath(__file__))
    venv_py = os.path.join(current_dir, "AGRO", "backend", "venv2", "Scripts", "python.exe")
    if os.path.exists(venv_py):
        return venv_py

    return sys.executable

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    backend_script = os.path.join(current_dir, "AGRO", "backend", "calculate_kfold_cv.py")
    if not os.path.exists(backend_script):
        backend_script = os.path.join(current_dir, "backend", "calculate_kfold_cv.py")

    py_bin = find_python()
    cmd = [py_bin, backend_script] + sys.argv[1:]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
