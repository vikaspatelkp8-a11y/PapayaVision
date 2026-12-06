#!/usr/bin/env python3
"""
AgroVision Root Runner for Uploaded Publication Tables and Graphs.
Executes AGRO/backend/generate_uploaded_tables_and_graphs.py
"""
import os
import subprocess
import sys

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(current_dir, "AGRO", "backend", "generate_uploaded_tables_and_graphs.py")
    if not os.path.exists(script_path):
        script_path = os.path.join(current_dir, "backend", "generate_uploaded_tables_and_graphs.py")
    
    cmd = [sys.executable, script_path] + sys.argv[1:]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)

