# mostpop_eval.py
import argparse
import math
import random

from util import data_partition  # util.py của SASRec repo

def build_popularity(train, itemnum):
    """
    Đếm độ phổ biến item dựa trên tập train (không dùng valid/test để tránh leakage).
    pop[i] = số lần item i xuất hiện trong train.
    """
    pop = [0] * (itemnum + 1)
    for u in range(1, len(train)):
        for it in train[u]:
            if 0 <= it <= itemnum:
                pop[it] += 1
    return pop

def sample_negatives(rng, itemnum, exclude_set, n):
    """
    Lấy n negative items theo uniform, loại trừ các item user đã từng interacted.
    """
    negs = []
    while len(negs) < n:
        j = rng.randint(1, itemnum)
        if j in exclude_set:
            continue
        negs.append(j)
    return negs

def eval_mostpop_test(dataset, pop, N=100, K=10, seed=2025):
    """
    Đánh giá MostPop trên TEST: pos = test[u][0]
    Candidate set = [pos] + N negatives
    Score = pop_count
    """
    train, valid, test, usernum, itemnum = dataset
    rng = random.Random(seed)

    ndcg_sum = 0.0
    hr_sum = 0.0
    valid_users = 0

    for u in range(1, usernum + 1):
        if len(train[u]) < 1 or len(test[u]) < 1:
            continue

        pos = test[u][0]
        exclude = set(train[u])
        exclude.update(valid[u])
        exclude.update(test[u])

        negs = sample_negatives(rng, itemnum, exclude, N)
        candidates = [pos] + negs

        # Score theo độ phổ biến
        scores = [pop[it] for it in candidates]

        # Rank giảm dần theo score; nếu tie thì dùng item_id để ổn định (deterministic)
        order = sorted(range(len(candidates)),
                       key=lambda idx: (-scores[idx], candidates[idx]))

        rank_pos = order.index(0)  # 0 là vị trí của pos trong candidates
        valid_users += 1

        if rank_pos < K:
            hr_sum += 1.0
            ndcg_sum += 1.0 / math.log2(rank_pos + 2)

    return (ndcg_sum / valid_users, hr_sum / valid_users) if valid_users > 0 else (0.0, 0.0)

def eval_mostpop_valid(dataset, pop, N=100, K=10, seed=2025):
    """
    Đánh giá MostPop trên VALID: pos = valid[u][0]
    Candidate set = [pos] + N negatives
    """
    train, valid, test, usernum, itemnum = dataset
    rng = random.Random(seed + 999)  # seed khác một chút cho valid

    ndcg_sum = 0.0
    hr_sum = 0.0
    valid_users = 0

    for u in range(1, usernum + 1):
        if len(train[u]) < 1 or len(valid[u]) < 1:
            continue

        pos = valid[u][0]
        exclude = set(train[u])
        exclude.update(valid[u])
        exclude.update(test[u])

        negs = sample_negatives(rng, itemnum, exclude, N)
        candidates = [pos] + negs
        scores = [pop[it] for it in candidates]

        order = sorted(range(len(candidates)),
                       key=lambda idx: (-scores[idx], candidates[idx]))

        rank_pos = order.index(0)
        valid_users += 1

        if rank_pos < K:
            hr_sum += 1.0
            ndcg_sum += 1.0 / math.log2(rank_pos + 2)

    return (ndcg_sum / valid_users, hr_sum / valid_users) if valid_users > 0 else (0.0, 0.0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Tên dataset giống như chạy SASRec (vd: taobao)")
    parser.add_argument("--N", default=100, type=int, help="Số negative samples (mặc định 100)")
    parser.add_argument("--K", default=10, type=int, help="Top-K (mặc định 10)")
    parser.add_argument("--seed", default=2025, type=int, help="Random seed để tái lập")
    args = parser.parse_args()

    dataset = data_partition(args.dataset)
    train, valid, test, usernum, itemnum = dataset

    print(f"Loaded dataset: users={usernum}, items={itemnum}")
    pop = build_popularity(train, itemnum)

    v_ndcg, v_hr = eval_mostpop_valid(dataset, pop, N=args.N, K=args.K, seed=args.seed)
    t_ndcg, t_hr = eval_mostpop_test(dataset, pop, N=args.N, K=args.K, seed=args.seed)

    print(f"\nMostPop baseline results (candidate set: 1 pos + {args.N} neg, K={args.K}):")
    print(f"Valid: NDCG@{args.K} = {v_ndcg:.4f}, HR@{args.K} = {v_hr:.4f}")
    print(f"Test : NDCG@{args.K} = {t_ndcg:.4f}, HR@{args.K} = {t_hr:.4f}")

if __name__ == "__main__":
    main()
