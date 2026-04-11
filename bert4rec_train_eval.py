# bert4rec_train_eval.py
import argparse
import random
import math
import numpy as np
import torch
import torch.nn as nn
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


class BERT4RecTrainDataset(Dataset):
    """
    Không dùng full softmax.
    Chỉ train trên vị trí mask:
    - seq masked
    - positive item ở vị trí mask
    - negative sampled item ở vị trí mask
    """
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
        pos_items = np.zeros([self.maxlen], dtype=np.int64)
        neg_items = np.zeros([self.maxlen], dtype=np.int64)

        offset = self.maxlen - len(seq)
        item_set = set(seq)

        masked_any = False
        for i, item in enumerate(seq):
            pos = offset + i
            if random.random() < self.mask_prob:
                masked_any = True
                pos_items[pos] = item
                neg_items[pos] = random_neq(1, self.itemnum + 1, item_set)

                r = random.random()
                if r < 0.8:
                    tokens[pos] = self.mask_token
                elif r < 0.9:
                    tokens[pos] = random.randint(1, self.itemnum)
                else:
                    tokens[pos] = item
            else:
                tokens[pos] = item

        if not masked_any:
            # bắt buộc mask vị trí cuối để có target
            last_pos = self.maxlen - 1
            original = seq[-1]
            tokens[last_pos] = self.mask_token
            pos_items[last_pos] = original
            neg_items[last_pos] = random_neq(1, self.itemnum + 1, item_set)

        return (
            torch.LongTensor(tokens),
            torch.LongTensor(pos_items),
            torch.LongTensor(neg_items),
        )


class BERT4Rec(nn.Module):
    def __init__(self, itemnum, hidden_units=64, maxlen=100, num_blocks=2, num_heads=2, dropout_rate=0.2):
        super().__init__()
        self.itemnum = itemnum
        self.mask_token = itemnum + 1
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

        pad_mask = seq.eq(0)
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        return h

    def forward(self, seq, pos_items, neg_items):
        h = self.encode(seq)
        pos_emb = self.item_emb(pos_items)
        neg_emb = self.item_emb(neg_items)

        pos_logits = (h * pos_emb).sum(-1)
        neg_logits = (h * neg_emb).sum(-1)
        return pos_logits, neg_logits

    def predict_last(self, seq, candidates):
        h = self.encode(seq)[:, -1, :]  # [1, hidden]
        cand = torch.LongTensor(candidates).to(seq.device)
        cand_emb = self.item_emb(cand)  # [num_candidates, hidden]
        scores = torch.matmul(h, cand_emb.t())  # [1, num_candidates]
        return scores.squeeze(0)


def bce_pairwise_loss(pos_logits, neg_logits, pos_items):
    istarget = (pos_items != 0).float()
    loss = -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
    loss += -torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
    return loss.sum() / torch.clamp(istarget.sum(), min=1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--batch_size", default=32, type=int)  # giảm mặc định để an toàn RAM
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--maxlen", default=100, type=int)
    parser.add_argument("--hidden_units", default=64, type=int)
    parser.add_argument("--num_blocks", default=2, type=int)
    parser.add_argument("--num_epochs", default=2, type=int)
    parser.add_argument("--num_heads", default=2, type=int)
    parser.add_argument("--dropout_rate", default=0.2, type=float)
    parser.add_argument("--mask_prob", default=0.15, type=float)
    parser.add_argument("--l2_emb", default=0.0, type=float)
    parser.add_argument("--N", default=100, type=int)
    parser.add_argument("--K", default=10, type=int)
    parser.add_argument("--seed", default=2025, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    dataset = data_partition(args.dataset)
    train, valid, test, usernum, itemnum = dataset
    print(f"Loaded dataset: users={usernum}, items={itemnum}")

    train_ds = BERT4RecTrainDataset(
        train=train,
        usernum=usernum,
        itemnum=itemnum,
        maxlen=args.maxlen,
        mask_prob=args.mask_prob,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = BERT4Rec(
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
        hist = seq_items[-(args.maxlen - 1):]
        seq[-len(hist)-1:-1] = hist
        seq[-1] = itemnum + 1  # mask token ở cuối
        seq = torch.LongTensor(seq).unsqueeze(0).to(args.device)

        with torch.no_grad():
            scores = model.predict_last(seq, candidates)
        return scores.detach().cpu().numpy().tolist()

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_step = 0

        for seq, pos_items, neg_items in train_loader:
            seq = seq.to(args.device)
            pos_items = pos_items.to(args.device)
            neg_items = neg_items.to(args.device)

            pos_logits, neg_logits = model(seq, pos_items, neg_items)
            loss = bce_pairwise_loss(pos_logits, neg_logits, pos_items)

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
            f"loss={total_loss / max(total_step,1):.4f} | "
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

    print("\nBest BERT4Rec results:")
    print(f"Valid: NDCG@{args.K} = {v_ndcg:.4f}, HR@{args.K} = {v_hr:.4f}")
    print(f"Test : NDCG@{args.K} = {t_ndcg:.4f}, HR@{args.K} = {t_hr:.4f}")


if __name__ == "__main__":
    main()