#!/usr/bin/env python3
"""
AgroVision Metric Graph Generator Runner
Root wrapper to execute backend/generate_metric_graphs.py
"""
import os
import sys
import subprocess

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    backend_script = os.path.join(current_dir, "AGRO", "backend", "generate_metric_graphs.py")
    if not os.path.exists(backend_script):
        backend_script = os.path.join(current_dir, "backend", "generate_metric_graphs.py")
    
    cmd = [sys.executable, backend_script] + sys.argv[1:]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
