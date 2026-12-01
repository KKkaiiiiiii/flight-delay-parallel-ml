# Flight Delay Prediction with Parallel Machine Learning

Predicting whether a U.S. domestic flight will arrive more than 15 minutes late, and measuring what three kinds of parallelism actually buy at the scale of **61 million flight records**: Dask for data preprocessing, multi-core CPU training for tree ensembles, and multi-GPU training with PyTorch Distributed Data Parallel (DDP).

Final project for **CSYE 7105: High Performance Parallel Machine Learning & AI**, Northeastern University (Spring 2026). Team 2: **Anqi Bao** and **Kaiqing Yuan**.

## Who did what

| Part | Owner | Scope |
|---|---|---|
| A | Anqi Bao | Pandas vs. Dask preprocessing, Random Forest and XGBoost CPU scaling |
| B | **Kaiqing Yuan** | FlightMLP model, single-GPU baseline, multi-GPU training with PyTorch DDP (`train_ddp.py`), the shared evaluation framework (speedup, efficiency, throughput, F1) and GPU utilization monitoring |

Both of us worked on the analysis and the final report.

## Dataset

[Airline Delay and Cancellation Data, 2009–2018](https://www.kaggle.com/datasets/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018) (Kaggle), originally from the U.S. Bureau of Transportation Statistics.

- 61,173,422 flights, 28 columns, 7.9 GB across 10 yearly CSV files
- After removing cancelled flights and rows with no arrival delay: 60,060,227 flights, an 18.09% delay rate
- Target `IS_DELAYED` = arrival delay over 15 minutes (the FAA definition)

The data is not included in this repo. Download it from Kaggle and put the CSVs in `~/flight_data/`.

## Results

Hardware: Northeastern Explorer HPC cluster, 4× NVIDIA Tesla P100 (PCIe 3.0, no NVLink), 4 CPU cores, 32 GB RAM.

| Method | Workers | Time (s) | Speedup | F1 |
|---|---|---|---|---|
| Pandas preprocessing (baseline) | 1 | 180.2 | 1.00x | – |
| Dask preprocessing | 4 | 100.0 | 1.80x | – |
| Random Forest | 1 → 4 cores | 66.3 → 22.1 | 3.00x | 0.347 |
| XGBoost | 1 → 4 cores | 5.2 → 5.0 | 1.04x | 0.341 |
| FlightMLP, 1 GPU | 1 | 61.9 | 1.00x | 0.343 |
| FlightMLP, DDP | 2 GPUs | 57.0 | 1.09x | 0.344 |
| FlightMLP, DDP | 4 GPUs | 66.2 | 0.94x | 0.341 |

![DDP speedup, time and throughput](figures/ddp_speedup.png)

## What we learned

- **DDP doesn't help a small model on PCIe.** FlightMLP has 43,265 parameters, so each step all-reduces only about 173 KB of gradients. On PCIe that synchronization costs more than the few milliseconds of compute it saves. 2 GPUs reach 1.09x; 4 GPUs are slower than one.
- **GPU utilization can mislead.** It rose from 8% (1 GPU) to 49.5% (4 GPUs), but nvidia-smi counts NCCL all-reduce time as utilization: the extra "work" was communication, not training.
- **Throughput and wall-clock time differ.** 2 GPUs processed 19.4% more samples per second, but validation runs on rank 0 over the full validation set, a fixed cost that doesn't shrink with more GPUs.
- **Random Forest scales and XGBoost doesn't.** Trees in a forest are independent (3.00x on 4 cores); boosting builds trees one after another (1.04x). Even so, single-core XGBoost was 12.7x faster than Random Forest.
- **A silent Dask bug.** Calling `client.close()` before creating a client made Dask fall back to a single-threaded scheduler with no error. It still produced correct results, just 77% slower than Pandas, until the setup order was fixed.

![GPU utilization and memory](figures/gpu_utilization.png)

## Model (Part B)

FlightMLP is a feedforward network on four features known before departure: `MONTH`, `DAY_OF_WEEK`, `CRS_DEP_TIME` and `DISTANCE`.

```
Linear(4→256) + BatchNorm + ReLU + Dropout(0.3)
Linear(256→128) + BatchNorm + ReLU + Dropout(0.3)
Linear(128→64) + ReLU
Linear(64→1)  →  BCEWithLogitsLoss(pos_weight=4.0)
```

- Adam (lr 1e-3), batch size 4,096, 5 epochs, about 3.15M samples split 80/20
- `StandardScaler` is fitted on the training split only, so no validation statistics leak into training
- `pos_weight=4.0` offsets the roughly 4.5:1 ratio of on-time to delayed flights
- Part A's tree models also use post-flight delay-cause columns, which leak the answer; Part B leaves them out to model a real pre-departure prediction

**Running DDP from Jupyter.** `torch.multiprocessing.spawn` can't import functions defined in notebook cells, so the DDP code lives in `train_ddp.py`. The notebook launches it with `torchrun`, which sets the rank and world size. Each rank trains on its own shard via `DistributedSampler`, gradients are averaged with NCCL all-reduce, and a background thread polls `nvidia-smi` every second for the utilization chart.

## Repository

```
flight_delay_parallel_ml.ipynb   full pipeline: EDA, Part A, Part B, evaluation
train_ddp.py                     multi-GPU DDP training script launched by torchrun
figures/                         charts used in the report
```

## Running it

The code was written for a Slurm GPU cluster, and the paths point to the home directory there (`~/flight_data/`, `~/csye7105/Final/`). Change them before running elsewhere.

```bash
pip install -r requirements.txt

# DDP training on 2 GPUs (after the notebook has written the Parquet files)
torchrun --nproc_per_node=2 train_ddp.py 2
```

Software used: Python 3.12, PyTorch 2.2 (CUDA 12.3), scikit-learn 1.4, XGBoost 2.0, Dask 2024.6.
