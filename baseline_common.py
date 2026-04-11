# baseline_common.py
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset

from util import data_partition  # util.py của SASRec repo


def set_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def random_neq(l, r, s):
    t = random.randint(l, r - 1)
    while t in s:
        t = random.randint(l, r - 1)
    return t


def sample_negatives(rng, itemnum, exclude_set, n):
    negs = []
    while len(negs) < n:
        j = rng.randint(1, itemnum)
        if j in exclude_set:
            continue
        negs.append(j)
    return negs


def evaluate_topk(dataset, predict_fn, N=100, K=10, seed=2025, split="test"):
    train, valid, test, usernum, itemnum = dataset
    rng = random.Random(seed if split == "test" else seed + 999)

    ndcg_sum = 0.0
    hr_sum = 0.0
    valid_users = 0

    for u in range(1, usernum + 1):
        if len(train[u]) < 1:
            continue

        if split == "valid":
            if len(valid[u]) < 1:
                continue
            pos = valid[u][0]
            seq_for_eval = train[u]
        else:
            if len(test[u]) < 1:
                continue
            pos = test[u][0]
            seq_for_eval = train[u] + valid[u]

        exclude = set(train[u])
        exclude.update(valid[u])
        exclude.update(test[u])

        negs = sample_negatives(rng, itemnum, exclude, N)
        candidates = [pos] + negs

        scores = predict_fn(u, seq_for_eval, candidates)
        order = sorted(range(len(candidates)), key=lambda idx: -scores[idx])

        rank_pos = order.index(0)
        valid_users += 1

        if rank_pos < K:
            hr_sum += 1.0
            ndcg_sum += 1.0 / math.log2(rank_pos + 2)

    if valid_users == 0:
        return 0.0, 0.0
    return ndcg_sum / valid_users, hr_sum / valid_users


class BERT4RecTrainDataset(Dataset):
    def __init__(self, train, usernum, itemnum, maxlen=100, mask_prob=0.15):
        self.samples = []
        self.itemnum = itemnum
        self.mask_token = itemnum + 1
        self.maxlen = maxlen
        self.mask_prob = mask_prob

        for u in range(1, usernum + 1):
            seq = train[u]
            if len(seq) >= 2:
                self.samples.append(seq)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx][-self.maxlen:]
        tokens = np.zeros([self.maxlen], dtype=np.int64)
        labels = np.zeros([self.maxlen], dtype=np.int64)

        offset = self.maxlen - len(seq)
        for i, item in enumerate(seq):
            pos = offset + i
            if random.random() < self.mask_prob:
                labels[pos] = item
                r = random.random()
                if r < 0.8:
                    tokens[pos] = self.mask_token
                elif r < 0.9:
                    tokens[pos] = random.randint(1, self.itemnum)
                else:
                    tokens[pos] = item
            else:
                tokens[pos] = item

        if labels.sum() == 0:
            labels[-1] = tokens[-1]
            tokens[-1] = self.mask_token

        return torch.LongTensor(tokens), torch.LongTensor(labels)


class SeqTrainDataset(Dataset):
    """
    Dataset kiểu SASRec/CL4SRec:
    input seq, positive next item, negative sampled item
    """
    def __init__(self, train, usernum, itemnum, maxlen=100):
        self.samples = []
        self.itemnum = itemnum
        self.maxlen = maxlen

        for u in range(1, usernum + 1):
            seq = train[u]
            if len(seq) >= 2:
                self.samples.append(seq)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        tokens = np.zeros([self.maxlen], dtype=np.int64)
        pos = np.zeros([self.maxlen], dtype=np.int64)
        neg = np.zeros([self.maxlen], dtype=np.int64)

        nxt = seq[-1]
        item_set = set(seq)
        i = self.maxlen - 1

        for item in reversed(seq[:-1]):
            tokens[i] = item
            pos[i] = nxt
            if nxt != 0:
                neg[i] = random_neq(1, self.itemnum + 1, item_set)
            nxt = item
            i -= 1
            if i < 0:
                break

        return (
            torch.LongTensor(tokens),
            torch.LongTensor(pos),
            torch.LongTensor(neg),
        )


# ===== TiSASRec phần time-aware =====

def data_partition_with_time(fname):
    """
    data/<fname>.txt phải có 3 cột:
    user item timestamp
    """
    user_train = {}
    user_valid = {}
    user_test = {}
    time_train = {}
    time_valid = {}
    time_test = {}

    usernum = 0
    itemnum = 0
    User = {}
    Time = {}

    with open(f"data/{fname}.txt", "r") as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) < 3:
                raise ValueError("TiSASRec cần data/<dataset>.txt theo format: user item timestamp")
            u = int(parts[0])
            i = int(parts[1])
            t = int(float(parts[2]))

            usernum = max(usernum, u)
            itemnum = max(itemnum, i)
            User.setdefault(u, []).append(i)
            Time.setdefault(u, []).append(t)

    for u in range(1, usernum + 1):
        items = User.get(u, [])
        times = Time.get(u, [])
        nfeedback = len(items)

        if nfeedback < 3:
            user_train[u] = items
            user_valid[u] = []
            user_test[u] = []
            time_train[u] = times
            time_valid[u] = []
            time_test[u] = []
        else:
            user_train[u] = items[:-2]
            user_valid[u] = [items[-2]]
            user_test[u] = [items[-1]]

            time_train[u] = times[:-2]
            time_valid[u] = [times[-2]]
            time_test[u] = [times[-1]]

    item_dataset = [user_train, user_valid, user_test, usernum, itemnum]
    time_dataset = [time_train, time_valid, time_test, usernum, itemnum]
    return item_dataset, time_dataset


def compute_reltime_matrix(times, time_span=256):
    n = len(times)
    mat = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        if times[i] == 0:
            continue
        for j in range(n):
            if times[j] == 0:
                continue
            gap = abs(int(times[i]) - int(times[j]))
            mat[i, j] = min(gap, time_span)
    return mat


class TiSASRecTrainDataset(Dataset):
    def __init__(self, train_items, train_times, usernum, itemnum, maxlen=100, time_span=256):
        self.samples = []
        self.itemnum = itemnum
        self.maxlen = maxlen
        self.time_span = time_span

        for u in range(1, usernum + 1):
            seq = train_items[u]
            tim = train_times[u]
            if len(seq) >= 2:
                self.samples.append((seq, tim))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, tim = self.samples[idx]
        tokens = np.zeros([self.maxlen], dtype=np.int64)
        times = np.zeros([self.maxlen], dtype=np.int64)
        pos = np.zeros([self.maxlen], dtype=np.int64)
        neg = np.zeros([self.maxlen], dtype=np.int64)

        nxt = seq[-1]
        item_set = set(seq)
        i = self.maxlen - 1

        for item, t in zip(reversed(seq[:-1]), reversed(tim[:-1])):
            tokens[i] = item
            times[i] = t
            pos[i] = nxt
            if nxt != 0:
                neg[i] = random_neq(1, self.itemnum + 1, item_set)
            nxt = item
            i -= 1
            if i < 0:
                break

        time_matrix = compute_reltime_matrix(times, self.time_span)

        return (
            torch.LongTensor(tokens),
            torch.LongTensor(times),
            torch.LongTensor(time_matrix),
            torch.LongTensor(pos),
            torch.LongTensor(neg),
        )


def evaluate_topk_timeaware(
    item_dataset,
    time_dataset,
    predict_fn,
    N=100,
    K=10,
    seed=2025,
    split="test",
    maxlen=100,
    time_span=256
):
    train_i, valid_i, test_i, usernum, itemnum = item_dataset
    train_t, valid_t, test_t, _, _ = time_dataset

    rng = random.Random(seed if split == "test" else seed + 999)

    ndcg_sum = 0.0
    hr_sum = 0.0
    valid_users = 0

    for u in range(1, usernum + 1):
        if len(train_i[u]) < 1:
            continue

        if split == "valid":
            if len(valid_i[u]) < 1:
                continue
            pos = valid_i[u][0]
            seq_items = train_i[u]
            seq_times = train_t[u]
        else:
            if len(test_i[u]) < 1:
                continue
            pos = test_i[u][0]
            seq_items = train_i[u] + valid_i[u]
            seq_times = train_t[u] + valid_t[u]

        exclude = set(train_i[u])
        exclude.update(valid_i[u])
        exclude.update(test_i[u])

        negs = sample_negatives(rng, itemnum, exclude, N)
        candidates = [pos] + negs

        scores = predict_fn(u, seq_items, seq_times, candidates, maxlen=maxlen, time_span=time_span)
        order = sorted(range(len(candidates)), key=lambda idx: -scores[idx])

        rank_pos = order.index(0)
        valid_users += 1

        if rank_pos < K:
            hr_sum += 1.0
            ndcg_sum += 1.0 / math.log2(rank_pos + 2)

    if valid_users == 0:
        return 0.0, 0.0
    return ndcg_sum / valid_users, hr_sum / valid_users