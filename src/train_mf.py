import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import trange

MODELS = Path("models")

def main(k=64, lr=0.02, reg=0.05, epochs=10, seed=42):
    rng = np.random.default_rng(seed)
    train = pd.read_parquet(MODELS / "train.parquet")

    n_users = int(train["u"].max()) + 1
    n_items = int(train["m"].max()) + 1

    U = 0.1 * rng.standard_normal((n_users, k))
    V = 0.1 * rng.standard_normal((n_items, k))
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    global_mean = train["rating"].mean()

    # convert to numpy for speed
    u = train["u"].to_numpy()
    m = train["m"].to_numpy()
    r = train["rating"].to_numpy()

    idx = np.arange(len(train))

    for ep in trange(epochs, desc="training"):
        rng.shuffle(idx)
        se = 0.0
        for j in idx:
            uj = u[j]
            mj = m[j]
            pred = global_mean + bu[uj] + bi[mj] + U[uj].dot(V[mj])
            err = r[j] - pred
            se += err * err

            # updates
            bu[uj] += lr * (err - reg * bu[uj])
            bi[mj] += lr * (err - reg * bi[mj])

            Uu = U[uj].copy()
            U[uj] += lr * (err * V[mj] - reg * U[uj])
            V[mj] += lr * (err * Uu - reg * V[mj])

        rmse = np.sqrt(se / len(train))
        print(f"epoch {ep+1}/{epochs} rmse={rmse:.4f}")

    np.save(MODELS / "U.npy", U)
    np.save(MODELS / "V.npy", V)
    np.save(MODELS / "bu.npy", bu)
    np.save(MODELS / "bi.npy", bi)
    np.save(MODELS / "global_mean.npy", np.array([global_mean]))
    print("Saved embeddings to models/")

if __name__ == "__main__":
    main()
