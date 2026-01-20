import json
import os
import time
import zipfile
import urllib.request
import pandas as pd
import torch
import random
from torch.utils.data import Dataset

LOG_PATH = "/Users/khachaturinants/PycharmProjects/SASRec/.cursor/debug.log"

def _debug_log(payload):
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        pass


def load_and_process_data(config):
    url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    if not os.path.exists("ml-1m"):
        urllib.request.urlretrieve(url, "ml-1m.zip")
        with zipfile.ZipFile("ml-1m.zip", 'r') as zip_ref:
            zip_ref.extractall(".")

    names = ['user_id', 'item_id', 'rating', 'timestamp']
    df = pd.read_csv('ml-1m/ratings.dat', sep='::', header=None, names=names, engine='python')

    user_counts = df.groupby('user_id').size()
    active_users = user_counts[user_counts >= config.MIN_LEN].index
    df = df[df['user_id'].isin(active_users)].copy()
    df.sort_values(by=['user_id', 'timestamp'], inplace=True)

    unique_items = df['item_id'].unique()
    item_map = {item: i + 1 for i, item in enumerate(unique_items)}
    df['item_id'] = df['item_id'].map(item_map)
    num_items = len(unique_items)

    user_groups = df.groupby('user_id')['item_id'].apply(list)
    train_data, val_data, test_data = [], [], []

    for _, items in user_groups.items():
        if len(items) < 3:
            continue
        train_items = items[:-2]
        # Sliding-window training samples to use the full history.
        for end_idx in range(1, len(train_items)):
            start_idx = max(0, end_idx - config.MAX_LEN)
            train_data.append(train_items[start_idx:end_idx + 1])
        val_data.append((items[:-2], items[-2]))
        test_data.append((items[:-1], items[-1]))

    #region agent log
    train_lengths = [len(seq) for seq in train_data]
    _debug_log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H4",
        "location": "data_utils.py:load_and_process_data",
        "message": "Data split stats",
        "data": {
            "num_users": int(len(user_groups)),
            "num_items": int(num_items),
            "train_sequences": int(len(train_data)),
            "val_sequences": int(len(val_data)),
            "test_sequences": int(len(test_data)),
            "train_avg_len": float(sum(train_lengths) / max(len(train_lengths), 1)),
            "train_min_len": int(min(train_lengths)) if train_lengths else 0,
            "train_max_len": int(max(train_lengths)) if train_lengths else 0,
        },
        "timestamp": int(time.time() * 1000),
    })
    #endregion

    return train_data, val_data, test_data, num_items, item_map


def load_movie_titles():
    movie_titles = {}
    with open('ml-1m/movies.dat', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            movie_titles[int(parts[0])] = parts[1]
    return movie_titles


class SASRecDataset(Dataset):
    def __init__(self, sequences, num_items, max_len, is_training=True):
        self.sequences = sequences
        self.num_items = num_items
        self.max_len = max_len
        self.is_training = is_training
        #region agent log
        _debug_log({
            "sessionId": "debug-session",
            "runId": "pre-fix",
            "hypothesisId": "H4",
            "location": "data_utils.py:SASRecDataset.__init__",
            "message": "Dataset init",
            "data": {"is_training": bool(is_training), "num_sequences": int(len(sequences)), "max_len": int(max_len)},
            "timestamp": int(time.time() * 1000),
        })
        #endregion

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.is_training:
            seq = self.sequences[idx]
            seq_len = self.max_len
            if len(seq) > self.max_len + 1:
                seq = seq[-(self.max_len + 1):]
            tokens, pos_labels = seq[:-1], seq[1:]

            neg_labels = []
            for _ in range(len(tokens)):
                neg = random.randint(1, self.num_items)
                while neg in seq:
                    neg = random.randint(1, self.num_items)
                neg_labels.append(neg)

            pad_len = seq_len - len(tokens)
            tokens = [0] * pad_len + tokens
            pos_labels = [0] * pad_len + pos_labels
            neg_labels = [0] * pad_len + neg_labels

            return (torch.tensor(tokens, dtype=torch.long),
                    torch.tensor(pos_labels, dtype=torch.long),
                    torch.tensor(neg_labels, dtype=torch.long))
        else:
            history, target = self.sequences[idx]
            if len(history) > self.max_len:
                history = history[-self.max_len:]
            pad_len = self.max_len - len(history)
            input_ids = [0] * pad_len + history
            return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target, dtype=torch.long)