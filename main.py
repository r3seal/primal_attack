import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import multiprocessing as mp
from primal_attack import primal_attack

TIME_LIMIT = 180


def generate_lwe(n, m, q, S=[-1, 0, 1], E=[-1, 0, 1], seed=42):
    np.random.seed(seed)

    A = np.random.randint(0, q, size=(m, n))
    s = np.random.choice(S, size=n)
    e = np.random.choice(E, size=m)

    b = (A @ s + e) % q
    return A, b, s


def run_case(n, m, q, block_size, label):
    print("\n" + "=" * 60)
    print(f"CASE: {label}")
    print(f"n={n}, m={m}, q={q}, BKZ={block_size}")
    print("=" * 60)

    A, b, s_true = generate_lwe(n, m, q)

    print("\n[Public matrix A]")
    print(A)

    print("\n[Public vector b]")
    print(b)

    print("\n[True secret (hidden in real attack)]")
    print(s_true)

    start = time.time()
    s_rec = primal_attack(A, b, q, block_size=block_size)
    end = time.time()

    print("\n[Recovered secret]")
    print(s_rec)

    print("\n[Result]")
    if s_rec is None:
        print("FAILURE: no vector recovered")
    elif np.array_equal(s_rec, s_true):
        print("SUCCESS: exact secret recovered")
    else:
        print("FAILURE: candidate found but incorrect")

    print(f"\nTime: {end - start:.3f} sec")


def _worker(A, b, q, block_size, out_q):
    try:
        s_rec = primal_attack(A, b, q, block_size)
        out_q.put(("OK", s_rec))
    except Exception as e:
        out_q.put(("ERR", None))


def benchmark_case(n, m, q, block_size):
    A, b, s_true = generate_lwe(n, m, q)

    out_q = mp.Queue()
    p = mp.Process(target=_worker, args=(A, b, q, block_size, out_q))

    start = time.time()
    p.start()
    p.join(TIME_LIMIT)

    if p.is_alive():
        p.terminate()
        p.join()
        return TIME_LIMIT, "TIME"

    elapsed = time.time() - start

    if out_q.empty():
        return elapsed, "FAIL"

    status, s_rec = out_q.get()

    if status != "OK" or s_rec is None:
        return elapsed, "FAIL"

    if np.array_equal(s_rec, s_true):
        return elapsed, "SUCCESS"

    return elapsed, "FAIL"


def run_heatmap(q, block_size, n_values, m_values, title):

    times = np.full((len(m_values), len(n_values)), np.nan)
    status_grid = [[""] * len(n_values) for _ in range(len(m_values))]

    for i, m in tqdm(enumerate(m_values), position=0):
        for j, n in tqdm(enumerate(n_values), position=1, leave=False):

            elapsed, status = benchmark_case(n, m, q, block_size)

            if status == "SUCCESS":
                times[i, j] = elapsed
                status_grid[i][j] = "SUCCESS"

            elif status == "FAIL":
                times[i, j] = np.nan
                status_grid[i][j] = "FAIL"

            else:
                times[i, j] = np.nan
                status_grid[i][j] = "TIME"


    plt.figure(figsize=(10, 6))

    ax = sns.heatmap(
        times,
        cmap="Greens",
        annot=False,
        xticklabels=n_values,
        yticklabels=m_values,
        cbar_kws={"label": "Runtime (s)"}
    )
    ax.invert_yaxis()

    for i in range(len(m_values)):
        for j in range(len(n_values)):

            status = status_grid[i][j]

            if status == "SUCCESS":
                color = None
            elif status == "FAIL":
                color = "red"
            elif status == "TIME":
                color = "yellow"
            else:
                color = None

            ax.text(
                j + 0.5,
                i + 0.5,
                status if status != "SUCCESS" else f"{times[i,j]:.2f}s",
                ha="center",
                va="center",
                fontsize=8,
                bbox=dict(facecolor=color, alpha=0.6, edgecolor="none") if color else None
            )

    ax.set_xlabel("n")
    ax.set_ylabel("m")
    ax.set_title(f"{title} | q={q}, BKZ={block_size}")

    plt.tight_layout()
    plt.savefig(f"results/{title}_q={q}_BKZ={block_size}")
    plt.show()

# dwa pokazania ataków i porównania czasowe dla różnej wielkości macierzy
def run_experiments():
    run_case(
        n=10,
        m=10,
        q=101,
        block_size=10,
        label="Small"
    )

    run_case(
        n=30,
        m=30,
        q=199,
        block_size=20,
        label="Medium"
    )

    n_values = [4*i for i in range(1,8)]
    m_values = [8*i for i in range(1,8)]

    configs = [
        (101, 10, "Small"),
        (199, 20, "Medium"),
        (199, 30, "Hard"),
        (647, 40, "Expert"),
    ]

    for q, bkz, name in configs:
        run_heatmap(
            q=q,
            block_size=bkz,
            n_values=n_values,
            m_values=m_values,
            title=name
        )


if __name__ == "__main__":
    run_experiments()

