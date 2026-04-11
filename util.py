import random
import numpy as np
from collections import defaultdict


def data_partition(fname):
    """
    Đọc dữ liệu và chia tập Train/Valid/Test theo cơ chế Leave-one-out.
    Dữ liệu thô dự kiến có dạng: [user_id] [item_id]
    """
    usernum = 0
    itemnum = 0
    User = defaultdict(list)
    user_train = {}
    user_valid = {}
    user_test = {}

    # Đọc file dữ liệu
    f = open("data/%s.txt" % fname, "r")
    for line in f:
        u, i = line.rstrip().split(" ")
        u = int(u)
        i = int(i)
        usernum = max(u, usernum)
        itemnum = max(i, itemnum)
        User[u].append(i)

    # Chia dữ liệu cho từng user
    for user in User:
        nfeedback = len(User[user])
        if nfeedback < 3:
            user_train[user] = User[user]
            user_valid[user] = []
            user_test[user] = []
        else:
            # Item cuối cùng làm Test, item áp chót làm Valid, còn lại làm Train
            user_train[user] = User[user][:-2]
            user_valid[user] = [User[user][-2]]
            user_test[user] = [User[user][-1]]

    return [user_train, user_valid, user_test, usernum, itemnum]


def evaluate(model, dataset, args):
    """Đánh giá trên tập TEST"""
    [train, valid, test, usernum, itemnum] = dataset
    NDCG = 0.0
    HT = 0.0
    valid_user = 0.0

    users = range(1, usernum + 1)
    if len(users) > 1000:
        users = random.sample(users, 1000)

    for u in users:
        if len(train[u]) < 1 or len(test[u]) < 1:
            continue

        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        # Lấy lịch sử mua hàng từ Train + Valid để predict cho Test
        for i in reversed(train[u] + valid[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break

        rated = set(train[u] + valid[u] + test[u])
        rated.add(0)
        item_idx = [test[u][0]]
        # Negative sampling 100 items để đánh giá
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated:
                t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        # GỌI MODEL TF2 (Predict trả về logits của 101 items)
        predictions = -model.predict((np.array([seq]), np.array([item_idx])))
        predictions = predictions.numpy()[0]

        # Rank item positive (vị trí 0) dựa trên score
        rank = predictions.argsort().argsort()[0]

        valid_user += 1
        if rank < 10:
            NDCG += 1 / np.log2(rank + 2)
            HT += 1

    return NDCG / valid_user, HT / valid_user


def evaluate_valid(model, dataset, args):
    """Đánh giá trên tập VALID"""
    [train, valid, test, usernum, itemnum] = dataset
    NDCG = 0.0
    HT = 0.0
    valid_user = 0.0

    users = range(1, usernum + 1)
    if len(users) > 1000:
        users = random.sample(users, 1000)

    for u in users:
        if len(train[u]) < 1 or len(valid[u]) < 1:
            continue

        seq = np.zeros([args.maxlen], dtype=np.int32)
        idx = args.maxlen - 1
        for i in reversed(train[u]):
            seq[idx] = i
            idx -= 1
            if idx == -1:
                break

        rated = set(train[u] + valid[u])
        rated.add(0)
        item_idx = [valid[u][0]]
        for _ in range(100):
            t = np.random.randint(1, itemnum + 1)
            while t in rated:
                t = np.random.randint(1, itemnum + 1)
            item_idx.append(t)

        predictions = -model.predict((np.array([seq]), np.array([item_idx])))
        predictions = predictions.numpy()[0]

        rank = predictions.argsort().argsort()[0]

        valid_user += 1
        if rank < 10:
            NDCG += 1 / np.log2(rank + 2)
            HT += 1

    return NDCG / valid_user, HT / valid_user
