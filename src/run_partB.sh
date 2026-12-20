#!/bin/bash
cd /path/to/project; export OMP_NUM_THREADS=1; PY="python -W ignore"
$PY src/partB.py features 8 && $PY src/partB.py features
