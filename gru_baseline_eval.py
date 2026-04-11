# gru_baseline_eval.py
import argparse
import time
import random
import numpy as np
import tensorflow as tf

from util import data_partition, evaluate, evaluate_valid


class GRURec(tf.keras.Model):
    """
    Baseline GRU cho bài toán dự đoán next-item theo chuỗi.
    predict((seq, item_idx)) -> scores cho các candidate items (shape: [B, C])
    """
    def __init__(self, itemnum, hidden_units=50, dropout_rate=0.2):
        super().__init__()
        self.itemnum = itemnum
        self.hidden_units = hidden_units

        self.item_emb = tf.keras.layers.Embedding(
            input_dim=itemnum + 1,
            output_dim=hidden_units,
            mask_zero=True
        )
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.gru = tf.keras.layers.GRU(hidden_units)

    def encode_user(self, seq):
        # seq: [B, L]
        x = self.item_emb(seq)        # [B, L, H]
        x = self.dropout(x, training=True)
        h = self.gru(x)               # [B, H]
        return h

    def score_candidates(self, user_vec, item_ids):
        # user_vec: [B, H], item_ids: [B, C]
        item_vec = self.item_emb(item_ids)  # [B, C, H]
        # dot product -> [B, C]
        scores = tf.einsum("bh,bch->bc", user_vec, item_vec)
        return scores

    # Quan trọng: util.py đang gọi model.predict(...) và kỳ vọng trả về Tensor có .numpy()
    # nên ta override predict() để trả tf.Tensor (không dùng Keras predict mặc định).
    @tf.function
    def predict(self, inputs):
        seq, item_idx = inputs
        user_vec = self.encode_user(seq)
        scores = self.score_candidates(user_vec, item_idx)
        return scores


def pad_seq(items, maxlen):
    seq = np.zeros([maxlen], dtype=np.int32)
    idx = maxlen - 1
    for it in reversed(items):
        seq[idx] = it
        idx -= 1
        if idx < 0:
            break
    return seq


def sample_negative(itemnum, rated_set, rng):
    t = rng.randint(1, itemnum)
    while t in rated_set:
        t = rng.randint(1, itemnum)
    return t


def make_train_batch(train, usernum, itemnum, batch_size, maxlen, rng):
    """
    Tạo batch train theo kiểu sequential:
    - Chọn user ngẫu nhiên có đủ lịch sử
    - Chọn 1 vị trí target trong train[u]
    - seq = các item trước target (cắt/pad maxlen)
    - pos = item tại target
    - neg = random item chưa interacted (trong train[u])
    """
    seqs = np.zeros((batch_size, maxlen), dtype=np.int32)
    pos = np.zeros((batch_size,), dtype=np.int32)
    neg = np.zeros((batch_size,), dtype=np.int32)

    # để sampling nhanh, ta lặp đến khi đủ batch
    b = 0
    while b < batch_size:
        u = rng.randint(1, usernum)
        if u not in train:
            continue
        items = train[u]
        if items is None or len(items) < 2:
            continue

        # chọn target index trong [1 .. len(items)-1]
        t = rng.randint(1, len(items) - 1)
        hist = items[:t]
        pos_item = items[t]

        rated = set(items)
        rated.add(0)
        neg_item = sample_negative(itemnum, rated, rng)

        seqs[b] = pad_seq(hist, maxlen)
        pos[b] = pos_item
        neg[b] = neg_item
        b += 1

    return seqs, pos, neg


@tf.function
def train_step(model, optimizer, seq, pos, neg, l2_emb=0.0):
    """
    BPR loss: -log(sigmoid(s_pos - s_neg))
    """
    with tf.GradientTape() as tape:
        user_vec = model.encode_user(seq)  # [B, H]
        pos_vec = model.item_emb(pos)      # [B, H]
        neg_vec = model.item_emb(neg)      # [B, H]

        s_pos = tf.reduce_sum(user_vec * pos_vec, axis=-1)  # [B]
        s_neg = tf.reduce_sum(user_vec * neg_vec, axis=-1)  # [B]

        loss = -tf.reduce_mean(tf.math.log_sigmoid(s_pos - s_neg))

        if l2_emb > 0:
            loss += l2_emb * (
                tf.nn.l2_loss(pos_vec) + tf.nn.l2_loss(neg_vec) + tf.nn.l2_loss(user_vec)
            )

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--maxlen", default=100, type=int)
    parser.add_argument("--hidden_units", default=50, type=int)
    parser.add_argument("--num_epochs", default=4, type=int)
    parser.add_argument("--dropout_rate", default=0.2, type=float)
    parser.add_argument("--l2_emb", default=0.0, type=float)
    parser.add_argument("--seed", default=2025, type=int)
    parser.add_argument("--log_file", default="gru_baseline_log.txt", type=str)
    parser.add_argument("--steps_per_epoch", default=0, type=int,
                        help="0 = tự tính ~ usernum/batch_size; hoặc set thủ công")
    args = parser.parse_args()

    # Seed để tái lập
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    dataset = data_partition(args.dataset)
    train, valid, test, usernum, itemnum = dataset
    print(f"Loaded dataset: users={usernum}, items={itemnum}")

    model = GRURec(itemnum=itemnum,
                   hidden_units=args.hidden_units,
                   dropout_rate=args.dropout_rate)

    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr, beta_2=0.98, epsilon=1e-8)

    # steps/epoch
    if args.steps_per_epoch and args.steps_per_epoch > 0:
        steps_per_epoch = args.steps_per_epoch
    else:
        steps_per_epoch = max(1, usernum // args.batch_size)

    rng = random.Random(args.seed)

    with open(args.log_file, "w", encoding="utf-8") as f:
        T = 0.0
        t0 = time.time()

        for epoch in range(1, args.num_epochs + 1):
            # Train
            losses = []
            for step in range(steps_per_epoch):
                seq, pos, neg = make_train_batch(
                    train=train,
                    usernum=usernum,
                    itemnum=itemnum,
                    batch_size=args.batch_size,
                    maxlen=args.maxlen,
                    rng=rng
                )
                loss = train_step(
                    model,
                    optimizer,
                    tf.constant(seq),
                    tf.constant(pos),
                    tf.constant(neg),
                    l2_emb=args.l2_emb
                )
                losses.append(float(loss.numpy()))

            t1 = time.time() - t0
            T += t1
            avg_loss = sum(losses) / len(losses)

            print(f"\nEpoch {epoch} finished. Time: {T:.2f}s, avg_train_loss: {avg_loss:.6f}")
            print(f"Evaluating Epoch {epoch}...")

            # evaluate util.py (đang sample 1000 user nếu nhiều)
            t_test = evaluate(model, dataset, args)
            t_valid = evaluate_valid(model, dataset, args)

            print(
                f"Time: {T:.2f}s, valid (NDCG@10: {t_valid[0]:.4f}, HR@10: {t_valid[1]:.4f}), "
                f"test (NDCG@10: {t_test[0]:.4f}, HR@10: {t_test[1]:.4f})"
            )

            f.write(
                f"Epoch {epoch}: loss={avg_loss:.6f}, "
                f"Valid (NDCG@10={t_valid[0]:.6f}, HR@10={t_valid[1]:.6f}), "
                f"Test (NDCG@10={t_test[0]:.6f}, HR@10={t_test[1]:.6f})\n"
            )
            f.flush()

            t0 = time.time()

    print("Training Done. Log saved to:", args.log_file)


if __name__ == "__main__":
    main()
