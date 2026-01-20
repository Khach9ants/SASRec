import json
import os
import time
from config import config
from data_utils import load_and_process_data, SASRecDataset, load_movie_titles
from model import SASRec
from train import train_experiment_A, train_experiment_B
from torch.utils.data import DataLoader
import torch

LOG_PATH = "/Users/khachaturinants/PycharmProjects/SASRec/.cursor/debug.log"

def _debug_log(payload):
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        pass

#region agent log
_debug_log({
    "sessionId": "debug-session",
    "runId": "pre-fix",
    "hypothesisId": "H0",
    "location": "main.py:startup",
    "message": "Main started",
    "data": {"pid": os.getpid()},
    "timestamp": int(time.time() * 1000),
})
#endregion

# 1. Setup
train_seqs, val_seqs, test_seqs, num_items, item_map = load_and_process_data(config)
train_loader = DataLoader(SASRecDataset(train_seqs, num_items, config.MAX_LEN), batch_size=config.BATCH_SIZE,
                          shuffle=True)
val_loader = DataLoader(SASRecDataset(val_seqs, num_items, config.MAX_LEN, False), batch_size=config.BATCH_SIZE)
movie_titles = load_movie_titles()

# 2. Model
model = SASRec(num_items, config).to(config.DEVICE)

# 3. Experiments
train_experiment_A(model, train_loader, val_loader, num_items, config)

# Reinitialize for a clean comparison
model = SASRec(num_items, config).to(config.DEVICE)
train_experiment_B(model, train_loader, val_loader, num_items, config)


# 4. Final Inference
def predict(user_history_ids, top_k=5):
    model.eval()
    mapped_history = [item_map[i] for i in user_history_ids if i in item_map]
    pad_len = config.MAX_LEN - len(mapped_history)
    input_tensor = torch.tensor([0] * pad_len + mapped_history, dtype=torch.long).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        out = model(input_tensor)
        last_hidden = out[:, -1, :]
        all_item_emb = model.item_emb.weight[1:]
        logits = torch.matmul(last_hidden, all_item_emb.t()).squeeze(0)
        # Exclude items already seen in the provided history.
        if mapped_history:
            seen_idx = torch.tensor([i - 1 for i in mapped_history], device=logits.device, dtype=torch.long)
            logits.index_fill_(0, seen_idx, float("-inf"))
        _, indices = torch.topk(logits, k=top_k)

    reverse_map = {v: k for k, v in item_map.items()}
    print(f"\nRecommendations:")
    for i, idx in enumerate(indices):
        m_id = int(reverse_map[idx.item() + 1])
        print(f"{i + 1}. {movie_titles.get(m_id, 'Unknown')} (ID: {m_id})")


predict([1, 260, 1196])