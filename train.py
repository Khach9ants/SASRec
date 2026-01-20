import json
import time
import torch
import torch.nn as nn
import numpy as np

LOG_PATH = "/Users/khachaturinants/PycharmProjects/SASRec/.cursor/debug.log"

def _debug_log(payload):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        pass

def evaluate(model, dataloader, num_items, config, k=10):
    model.eval()
    hits, ndcgs, count = 0, 0, 0
    all_item_indices = torch.arange(1, num_items + 1, device=config.DEVICE)
    with torch.no_grad():
        all_item_emb = model.item_emb(all_item_indices)
        for batch_seq, batch_target in dataloader:
            batch_seq, batch_target = batch_seq.to(config.DEVICE), batch_target.to(config.DEVICE)
            last_emb = model(batch_seq)[:, -1, :]
            logits = torch.matmul(last_emb, all_item_emb.t())
            # Exclude items already seen in the input sequence from ranking.
            # batch_seq uses item ids in [0..num_items], where 0 is padding.
            seen_mask = torch.zeros((batch_seq.size(0), num_items + 1), device=batch_seq.device, dtype=torch.bool)
            seen_mask.scatter_(1, batch_seq.clamp(min=0, max=num_items), True)
            seen_mask[:, 0] = False  # keep padding out of consideration
            logits = logits.masked_fill(seen_mask[:, 1:], float("-inf"))
            _, top_k_indices = torch.topk(logits, k=k, dim=1)
            top_k_items = top_k_indices + 1
            for i in range(len(batch_target)):
                target = batch_target[i].item()
                pred_list = top_k_items[i].tolist()
                if target in pred_list:
                    hits += 1
                    ndcgs += 1.0 / np.log2(pred_list.index(target) + 2)
            count += len(batch_target)
    #region agent log
    _debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H3",
        "location": "train.py:evaluate",
        "message": "Eval summary",
        "data": {"k": k, "hits": hits, "count": count, "hr": hits / max(count, 1), "ndcg": ndcgs / max(count, 1)},
        "timestamp": int(time.time() * 1000),
    })
    #endregion
    return hits / count, ndcgs / count

def train_experiment_A(model, train_loader, val_loader, num_items, config):
    print("Start Training (Experiment A: BCE Loss)...")
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    #region agent log
    _debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H1",
        "location": "train.py:train_experiment_A",
        "message": "Experiment A start",
        "data": {
            "criterion_reduction": getattr(criterion, "reduction", None),
            "lr": config.LEARNING_RATE,
            "item_emb_mean": float(model.item_emb.weight.mean().item()),
        },
        "timestamp": int(time.time() * 1000),
    })
    #endregion
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        for batch_idx, (b_in, b_pos, b_neg) in enumerate(train_loader):
            b_in, b_pos, b_neg = b_in.to(config.DEVICE), b_pos.to(config.DEVICE), b_neg.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(b_in)
            pos_scores = (logits * model.item_emb(b_pos)).sum(dim=-1)
            neg_scores = (logits * model.item_emb(b_neg)).sum(dim=-1)
            mask = (b_pos != 0).float()
            if batch_idx == 0:
                #region agent log
                _debug_log({
                    "sessionId": "debug-session",
                    "runId": "pre-fix",
                    "hypothesisId": "H1",
                    "location": "train.py:train_experiment_A",
                    "message": "Experiment A first batch stats",
                    "data": {
                        "mask_sum": float(mask.sum().item()),
                        "mask_mean": float(mask.mean().item()),
                        "pos_scores_mean": float(pos_scores.mean().item()),
                        "neg_scores_mean": float(neg_scores.mean().item()),
                    },
                    "timestamp": int(time.time() * 1000),
                })
                #endregion
            pos_loss = (criterion(pos_scores, torch.ones_like(pos_scores)) * mask).sum() / mask.sum()
            neg_loss = (criterion(neg_scores, torch.zeros_like(neg_scores)) * mask).sum() / mask.sum()
            loss = pos_loss + neg_loss
            if batch_idx == 0:
                #region agent log
                _debug_log({
                    "sessionId": "debug-session",
                    "runId": "pre-fix",
                    "hypothesisId": "H1",
                    "location": "train.py:train_experiment_A",
                    "message": "Experiment A first batch loss",
                    "data": {"loss": float(loss.item()), "pos_loss": float(pos_loss.item()), "neg_loss": float(neg_loss.item())},
                    "timestamp": int(time.time() * 1000),
                })
                #endregion
            loss.backward(); optimizer.step(); total_loss += loss.item()
        hr, ndcg = evaluate(model, val_loader, num_items, config)
        print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} | Val HR@10: {hr:.4f}")

def train_experiment_B(model, train_loader, val_loader, num_items, config):
    print("\nSTARTING EXPERIMENT B: FULL SOFTMAX")
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    #region agent log
    _debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H2",
        "location": "train.py:train_experiment_B",
        "message": "Experiment B start",
        "data": {
            "criterion_ignore_index": getattr(criterion, "ignore_index", None),
            "lr": config.LEARNING_RATE,
            "item_emb_mean": float(model.item_emb.weight.mean().item()),
        },
        "timestamp": int(time.time() * 1000),
    })
    #endregion
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        for b_in, b_pos, _ in train_loader:
            b_in, b_pos = b_in.to(config.DEVICE), b_pos.to(config.DEVICE)
            optimizer.zero_grad()
            logits = model(b_in)
            all_item_scores = torch.matmul(logits, model.item_emb.weight.t())
            loss = criterion(all_item_scores.view(-1, num_items + 1), b_pos.view(-1))
            loss.backward(); optimizer.step(); total_loss += loss.item()
        hr, ndcg = evaluate(model, val_loader, num_items, config)
        print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f} | Val HR@10: {hr:.4f}")