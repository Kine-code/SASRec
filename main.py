import utils.http_session
import utils.transport
import utils.session
import os
import time
import argparse
import numpy as np
import tensorflow as tf
from sampler import WarpSampler
from model import SASRec
from tqdm import tqdm
from util import data_partition, evaluate, evaluate_valid

# Cấu hình GPU để tránh chiếm dụng toàn bộ bộ nhớ ngay lập tức
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)


def str2bool(s):
    if s not in {"False", "True"}:
        raise ValueError("Not a valid boolean string")
    return s == "True"


# --- 1. ARGUMENT PARSING ---
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--train_dir", required=True)
parser.add_argument("--batch_size", default=128, type=int)
parser.add_argument("--lr", default=0.001, type=float)
parser.add_argument("--maxlen", default=100, type=int)
parser.add_argument("--hidden_units", default=50, type=int)
parser.add_argument("--num_blocks", default=2, type=int)
parser.add_argument("--num_epochs", default=4, type=int)
parser.add_argument("--num_heads", default=1, type=int)
parser.add_argument("--dropout_rate", default=0.5, type=float)
parser.add_argument("--l2_emb", default=0.0, type=float)

if __name__ == "__main__":
    args = parser.parse_args()

    # Tạo thư mục log
    model_dir = args.dataset + "_" + args.train_dir
    if not os.path.isdir(model_dir):
        os.makedirs(model_dir)

    with open(os.path.join(model_dir, "args.txt"), "w") as f:
        f.write(
            "\n".join(
                [
                    str(k) + "," + str(v)
                    for k, v in sorted(vars(args).items(), key=lambda x: x[0])
                ]
            )
        )

    # --- 2. DATA PREPARATION ---
    # Sử dụng hàm data_partition từ util.py của bạn
    dataset = data_partition(args.dataset)
    [user_train, user_valid, user_test, usernum, itemnum] = dataset
    num_batch = len(user_train) // args.batch_size
    cc = sum([len(user_train[u]) for u in user_train])
    print("Average sequence length: %.2f" % (cc / len(user_train)))

    # --- 3. MODEL & OPTIMIZER INITIALIZATION ---
    model = SASRec(usernum, itemnum, args)

    # Khởi tạo Optimizer (Beta2=0.98 như bản gốc SASRec)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=args.lr, beta_2=0.98, epsilon=1e-8
    )
    model.compile(optimizer=optimizer)

    sampler = WarpSampler(
        user_train,
        usernum,
        itemnum,
        batch_size=args.batch_size,
        maxlen=args.maxlen,
        n_workers=3,
    )

    # Log file
    log_path = os.path.join(model_dir, "log.txt")
    f = open(log_path, "w")

    # --- 4. TRAINING LOOP ---
    T = 0.0
    t0 = time.time()

    try:
        for epoch in range(1, args.num_epochs + 1):
            # Progress bar cho mỗi epoch
            pbar = tqdm(
                range(num_batch), total=num_batch, ncols=70, leave=False, unit="b"
            )

            for step in pbar:
                u, seq, pos, neg = sampler.next_batch()

                # Ép kiểu numpy array để TF2 nhận diện tensor
                u, seq, pos, neg = (
                    np.array(u),
                    np.array(seq),
                    np.array(pos),
                    np.array(neg),
                )

                # Thực hiện bước huấn luyện thông qua custom train_step trong model.py
                inputs = (np.array(seq), np.array(pos), np.array(neg))
                metrics = model.train_step((inputs, None))

                pbar.set_description(
                    f"Epoch {epoch} Loss: {metrics['loss']:.4f} AUC: {metrics['auc']:.4f}"
                )

            # --- 5. EVALUATION ---
            if epoch % 1 == 0:
                t1 = time.time() - t0
                T += t1
                print(f"\nEvaluating Epoch {epoch}...")

                # Gọi hàm evaluate từ util.py (đã sửa đổi để dùng model.predict)
                t_test = evaluate(model, dataset, args)
                t_valid = evaluate_valid(model, dataset, args)

                print(
                    f"Time: {T:.2f}s, valid (NDCG@10: {t_valid[0]:.4f}, HR@10: {t_valid[1]:.4f}), "
                    f"test (NDCG@10: {t_test[0]:.4f}, HR@10: {t_test[1]:.4f})"
                )

                f.write(f"Epoch {epoch}: Valid {t_valid}, Test {t_test}\n")
                f.flush()
                t0 = time.time()  # Reset timer

    except Exception as e:
        print(f"\nError occurred: {e}")
        sampler.close()
        f.close()
        exit(1)

    f.close()
    sampler.close()
    print("Training Done")
