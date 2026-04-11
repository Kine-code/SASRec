# cl4srec_train_eval.py
import argparse
import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from util import data_partition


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


class SeqTrainDataset(Dataset):
    """
    Dữ liệu train kiểu SASRec:
    seq, pos, neg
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


class SASRecEncoder(nn.Module):
    def __init__(self, itemnum, hidden_units=64, maxlen=100, num_blocks=2, num_heads=2, dropout_rate=0.2):
        super().__init__()
        self.itemnum = itemnum
        self.hidden_units = hidden_units
        self.maxlen = maxlen

        self.item_emb = nn.Embedding(itemnum + 2, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, hidden_units)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_units,
            nhead=num_heads,
            dim_feedforward=hidden_units * 4,
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)
        self.layernorm = nn.LayerNorm(hidden_units)
        self.dropout = nn.Dropout(dropout_rate)

    def encode(self, seq):
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)

        x = self.item_emb(seq) * (self.hidden_units ** 0.5)
        x = x + self.pos_emb(pos)
        x = self.dropout(self.layernorm(x))

        causal_mask = torch.triu(torch.ones(L, L, device=seq.device), diagonal=1).bool()
        h = self.encoder(x, mask=causal_mask, src_key_padding_mask=seq.eq(0))
        return h

    def forward(self, seq, pos_items, neg_items):
        h = self.encode(seq)
        pos_emb = self.item_emb(pos_items)
        neg_emb = self.item_emb(neg_items)

        pos_logits = (h * pos_emb).sum(-1)
        neg_logits = (h * neg_emb).sum(-1)
        return h, pos_logits, neg_logits

    def predict_last(self, seq, candidates):
        h = self.encode(seq)[:, -1, :]
        cand_emb = self.item_emb(torch.LongTensor(candidates).to(seq.device))
        scores = torch.matmul(h, cand_emb.t())
        return scores.squeeze(0)


def crop_aug(seq, min_keep=2):
    items = [x for x in seq.tolist() if x > 0]
    if len(items) <= min_keep:
        return seq.clone()

    keep = random.randint(max(min_keep, len(items) // 2), len(items))
    start = random.randint(0, len(items) - keep)
    cropped = items[start:start + keep]

    out = [0] * len(seq)
    out[-len(cropped):] = cropped
    return torch.LongTensor(out)


def mask_aug(seq, itemnum, mask_ratio=0.2):
    out = seq.clone()
    nz = (out > 0).nonzero(as_tuple=False).view(-1)
    if len(nz) == 0:
        return out

    m = max(1, int(mask_ratio * len(nz)))
    idx = nz[torch.randperm(len(nz))[:m]]
    # dùng itemnum + 1 như special token
    out[idx] = itemnum + 1
    return out


def reorder_aug(seq):
    items = [int(x) for x in seq.tolist() if x > 0]
    if len(items) < 4:
        return seq.clone()

    seg = max(2, len(items) // 5)
    start = random.randint(0, len(items) - seg)
    part = items[start:start + seg]
    random.shuffle(part)
    items[start:start + seg] = part

    out = [0] * len(seq)
    out[-len(items):] = items
    return torch.LongTensor(out)


def seq_pool(h, seq):
    mask = (seq > 0).float().unsqueeze(-1)
    denom = torch.clamp(mask.sum(1), min=1.0)
    return (h * mask).sum(1) / denom


def info_nce(z1, z2, temperature=0.2):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)

    logits = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)

    loss1 = F.cross_entropy(logits, labels)
    loss2 = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss1 + loss2)


def bce_loss(pos_logits, neg_logits, pos_items):
    istarget = (pos_items != 0).float()
    loss = -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
    loss += -torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
    return loss.sum() / torch.clamp(istarget.sum(), min=1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--maxlen", default=100, type=int)
    parser.add_argument("--hidden_units", default=64, type=int)
    parser.add_argument("--num_blocks", default=2, type=int)
    parser.add_argument("--num_epochs", default=2, type=int)
    parser.add_argument("--num_heads", default=2, type=int)
    parser.add_argument("--dropout_rate", default=0.2, type=float)
    parser.add_argument("--l2_emb", default=0.0, type=float)
    parser.add_argument("--cl_weight", default=0.1, type=float)
    parser.add_argument("--temperature", default=0.2, type=float)
    parser.add_argument("--N", default=100, type=int)
    parser.add_argument("--K", default=10, type=int)
    parser.add_argument("--seed", default=2025, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    dataset = data_partition(args.dataset)
    train, valid, test, usernum, itemnum = dataset
    print(f"Loaded dataset: users={usernum}, items={itemnum}")

    train_ds = SeqTrainDataset(train, usernum, itemnum, maxlen=args.maxlen)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = SASRecEncoder(
        itemnum=itemnum,
        hidden_units=args.hidden_units,
        maxlen=args.maxlen,
        num_blocks=args.num_blocks,
        num_heads=args.num_heads,
        dropout_rate=args.dropout_rate,
    ).to(args.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_emb)

    best_valid = -1.0
    best_state = None

    def predict_fn(u, seq_items, candidates):
        seq = [0] * args.maxlen
        hist = seq_items[-args.maxlen:]
        seq[-len(hist):] = hist
        seq = torch.LongTensor(seq).unsqueeze(0).to(args.device)

        with torch.no_grad():
            scores = model.predict_last(seq, candidates)
        return scores.detach().cpu().numpy().tolist()

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_step = 0

        for seq, pos, neg in train_loader:
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)

            _, pos_logits, neg_logits = model(seq, pos, neg)
            rec_loss = bce_loss(pos_logits, neg_logits, pos)

            # tạo 2 augmentation views
            aug1_list = []
            aug2_list = []
            for s in seq.cpu():
                a1 = crop_aug(s)
                a2 = random.choice([
                    mask_aug(s, itemnum=itemnum),
                    reorder_aug(s)
                ])
                aug1_list.append(a1)
                aug2_list.append(a2)

            aug1 = torch.stack(aug1_list).to(args.device)
            aug2 = torch.stack(aug2_list).to(args.device)

            z1 = seq_pool(model.encode(aug1), aug1)
            z2 = seq_pool(model.encode(aug2), aug2)

            cl_loss = info_nce(z1, z2, temperature=args.temperature)
            loss = rec_loss + args.cl_weight * cl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            total_step += 1

        model.eval()
        v_ndcg, v_hr = evaluate_topk(dataset, predict_fn, N=args.N, K=args.K, seed=args.seed, split="valid")
        t_ndcg, t_hr = evaluate_topk(dataset, predict_fn, N=args.N, K=args.K, seed=args.seed, split="test")

        print(
            f"Epoch {epoch:03d} | "
            f"loss={total_loss / max(total_step, 1):.4f} | "
            f"Valid NDCG@{args.K}={v_ndcg:.4f} HR@{args.K}={v_hr:.4f} | "
            f"Test NDCG@{args.K}={t_ndcg:.4f} HR@{args.K}={t_hr:.4f}"
        )

        if v_ndcg + v_hr > best_valid:
            best_valid = v_ndcg + v_hr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    v_ndcg, v_hr = evaluate_topk(dataset, predict_fn, N=args.N, K=args.K, seed=args.seed, split="valid")
    t_ndcg, t_hr = evaluate_topk(dataset, predict_fn, N=args.N, K=args.K, seed=args.seed, split="test")

    print("\nBest CL4SRec results:")
    print(f"Valid: NDCG@{args.K} = {v_ndcg:.4f}, HR@{args.K} = {v_hr:.4f}")
    print(f"Test : NDCG@{args.K} = {t_ndcg:.4f}, HR@{args.K} = {t_hr:.4f}")


if __name__ == "__main__":
    main()