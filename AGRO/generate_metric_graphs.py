#!/usr/bin/env python3
"""
AgroVision Root Runner for Model Metric & Comparison Graphs
Usage:
    py generate_metric_graphs.py
or
    python generate_metric_graphs.py
"""

import os
import sys
import subprocess

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    backend_script = os.path.join(current_dir, "backend", "generate_metric_graphs.py")
    
    if not os.path.exists(backend_script):
        # Already inside backend
        backend_script = os.path.join(current_dir, "generate_metric_graphs.py")
        
    print(f">> Executing: {backend_script}")
    cmd = [sys.executable, backend_script]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
