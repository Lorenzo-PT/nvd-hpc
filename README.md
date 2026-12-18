# Parallel Vulnerability-Intelligence Mining from the NVD

CIIC 5019 – High-Performance Computing. Hybrid MPI (mpi4py) + OpenMP (C via ctypes) + CUDA (PyCUDA)
pipeline, parses NVD 2.0 CVE records, builds hashed TF-IDF vectors, and finds top-K most
similar CVEs using cosine similarity on the GPU.

## Pipeline
1. **MPI:**
2. **OpenMP (`omp.c`):**
3. **Gather:**
4. **CUDA (`cuda_calc.cu`):** 

## Requirements
- WSL2 Ubuntu, OpenMPI, gcc with OpenMP, CUDA Toolkit (`nvcc`), Python 3
- `pip install -r requirements.txt`
- Tested on: <CPU model>, 16 cores, 32 GB RAM, <GPU model>

## Data
Download `nvdcve-2.0-YYYY.json.zip` files from <where you got them> and place them in `nvd_files/`.

## Run
```bash
mpirun -np 4 --bind-to none -x OMP_NUM_THREADS=4 python main.py
```
Optional environment variables: `MAX_DOCS`, `BLOCK`, `QUERIES`, `DIM`, `TAG`.

## Experiments
`test3.sh`, `test4.sh`, ... reproduce the scaling tests. Results are appended to `results.csv`.

## Results
<table or graphs from figures/>

## Known limitations
- Loading the zip files is serial on rank 0 and dominates runtime (Amdahl's Law).
- The GPU top-K kernel is simple and not memory-optimized.
