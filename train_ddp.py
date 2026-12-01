import os, time, sys, threading, subprocess, json
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import dask.dataframe as dd

FEATURES = ["MONTH", "DAY_OF_WEEK", "CRS_DEP_TIME", "DISTANCE"]
TARGET = "IS_DELAYED"

gpu_util_records = []
monitoring = True

def monitor_gpu():
    while monitoring:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True
            )
            lines = result.stdout.strip().split("\n")
            utils, mems = [], []
            for line in lines:
                parts = line.strip().split(", ")
                if len(parts) == 2:
                    utils.append(int(parts[0]))
                    mems.append(int(parts[1]))
            if utils:
                gpu_util_records.append({"time": time.time(), "utilization": utils, "memory_used": mems})
        except:
            pass
        time.sleep(1)

class FlightDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class FlightMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

def main():
    global monitoring
    world_size = int(sys.argv[1])
    n_epochs = 5
    batch_size = 4096

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    if rank == 0:
        monitor_thread = threading.Thread(target=monitor_gpu, daemon=True)
        monitor_thread.start()
        print(f"Starting DDP training with {world_size} GPUs")

    output_path = os.path.expanduser("~/flight_data/processed/")
    ddf = dd.read_parquet(output_path, columns=FEATURES + [TARGET])
    df_sample = ddf.head(5_000_000, compute=True).dropna()

    # Split first, then fit scaler only on train
    df_train, df_val = train_test_split(df_sample, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[FEATURES].values)
    X_val = scaler.transform(df_val[FEATURES].values)
    y_train = df_train[TARGET].values
    y_val = df_val[TARGET].values

    train_set = FlightDataset(X_train, y_train)
    val_set = FlightDataset(X_val, y_val)

    sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size*2,
                            shuffle=False, num_workers=4, pin_memory=True)

    model = FlightMLP().to(device)
    model = DDP(model, device_ids=[rank])
    pos_weight = torch.tensor([4.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    records = []
    total_start = time.time()

    for epoch in range(n_epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        total = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X).squeeze(), y)
            loss.backward()
            optimizer.step()
            total += len(y)

        epoch_time = time.time() - t0

        if rank == 0:
            model.eval()
            preds, labels = [], []
            with torch.no_grad():
                for X, y in val_loader:
                    out = torch.sigmoid(model.module(X.to(device)).squeeze())
                    preds.extend((out > 0.5).cpu().numpy())
                    labels.extend(y.numpy())
            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds)
            sps = total / epoch_time * world_size
            records.append({"epoch": epoch+1, "time": epoch_time,
                            "samples_per_sec": sps, "accuracy": acc, "f1": f1})
            print(f"Epoch {epoch+1} | Time: {epoch_time:.1f}s | "
                  f"Samples/sec: {sps:.0f} | Acc: {acc:.4f} | F1: {f1:.4f}")

    if rank == 0:
        monitoring = False
        total_time = time.time() - total_start
        print(f"Total training time: {total_time:.1f}s")
        torch.save(model.module.state_dict(), f"model_{world_size}gpu.pt")

        avg_util, avg_mem = [], []
        if gpu_util_records:
            n_gpus = len(gpu_util_records[0]["utilization"])
            for g in range(n_gpus):
                avg_util.append(round(sum(r["utilization"][g] for r in gpu_util_records) / len(gpu_util_records), 1))
                avg_mem.append(round(sum(r["memory_used"][g] for r in gpu_util_records) / len(gpu_util_records), 1))

        result_path = f"/home/yuan.kaiq/csye7105/Final/ddp_{world_size}gpu_results.json"
        with open(result_path, "w") as f:
            json.dump({"records": records, "total_time": total_time,
                       "avg_gpu_util": avg_util, "avg_gpu_mem": avg_mem,
                       "world_size": world_size}, f)
        print(f"Results saved. Avg GPU util: {avg_util}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
