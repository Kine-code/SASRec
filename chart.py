import re
import matplotlib.pyplot as plt

log_path = "dataset_default/log.txt"

pattern = re.compile(
    r"Epoch\s+(\d+):\s+Valid\s+\(np\.float64\(([^)]+)\),\s*([0-9.]+)\),\s*"
    r"Test\s+\(np\.float64\(([^)]+)\),\s*([0-9.]+)\)"
)

epochs, hr_test, ndcg_test, hr_valid, ndcg_valid = [], [], [], [], []

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        m = pattern.search(line)
        if not m:
            continue
        epoch = int(m.group(1))
        v_ndcg = float(m.group(2))
        v_hr = float(m.group(3))
        t_ndcg = float(m.group(4))
        t_hr = float(m.group(5))

        epochs.append(epoch)
        ndcg_valid.append(v_ndcg)
        hr_valid.append(v_hr)
        ndcg_test.append(t_ndcg)
        hr_test.append(t_hr)

# Vẽ biểu đồ
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.plot(epochs, hr_test, marker="o", linestyle="-", linewidth=2, label="HR@10 (Test)")
ax1.plot(epochs, hr_valid, marker="s", linestyle="--", linewidth=1.5, label="HR@10 (Valid)")
ax1.set_title("HR@10 theo epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Score")
ax1.set_xticks(epochs)
ax1.legend()

ax2.plot(epochs, ndcg_test, marker="o", linestyle="-", linewidth=2, label="NDCG@10 (Test)")
ax2.plot(epochs, ndcg_valid, marker="s", linestyle="--", linewidth=1.5, label="NDCG@10 (Valid)")
ax2.set_title("NDCG@10 theo epoch")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Score")
ax2.set_xticks(epochs)
ax2.legend()

# annotate điểm Test
for i, (h, n) in enumerate(zip(hr_test, ndcg_test)):
    ax1.annotate(f"{h:.3f}", (epochs[i], hr_test[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    ax2.annotate(f"{n:.3f}", (epochs[i], ndcg_test[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("sasrec_training_4epochs.png", dpi=300)
plt.show()
