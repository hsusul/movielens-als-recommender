import numpy as np
import pandas as pd
from pathlib import Path

MODELS = Path("models")

def precision_recall_at_k(recs, truth, k):
    recs_k = recs[:k]
    hit = len(set(recs_k) & set(truth))
    prec = hit / k
    rec = hit / max(1, len(truth))
    return prec, rec

def recommend_popularity(pop_rank, seen_items, k):
    """Return top-k items from pop_rank not in seen_items."""
    recs = []
    for m in pop_rank:
        if m not in seen_items:
            recs.append(m)
            if len(recs) == k:
                break
    return recs

def main(k=10, pos_thresh=4):
    train = pd.read_csv(MODELS / "train.csv")
    test  = pd.read_csv(MODELS / "test.csv")


    # ====== build seen + positives ======
    seen = train.groupby("u")["m"].apply(set).to_dict()
    pos  = test[test["rating"] >= pos_thresh].groupby("u")["m"].apply(list).to_dict()

    # ====== popularity ranking from train (most interactions) ======
    pop_rank = (
        train["m"].value_counts()
        .index
        .to_numpy()
        .tolist()
    )

    # ====== load MF model ======
    U = np.load(MODELS / "U_als.npy")  # (943, k)
    V = np.load(MODELS / "V_als.npy")  # (1682, k)
    bu = np.zeros(U.shape[0])
    bi = np.zeros(V.shape[0])
    global_mean = 0.0



    mf_p, mf_r = [], []
    pop_p, pop_r = [], []

    # Evaluate only users who have at least 1 positive item in test
    for u, truth in pos.items():
        seen_u = seen.get(u, set())

        # ---- MF recommendations ----
        scores = global_mean + bu[u] + bi + V @ U[u]  # shape (n_items,)
        if seen_u:
            scores[list(seen_u)] = -1e9
        mf_recs = np.argsort(-scores)[:k].tolist()
        p, r = precision_recall_at_k(mf_recs, truth, k)
        mf_p.append(p); mf_r.append(r)

        # ---- Popularity baseline ----
        pop_recs = recommend_popularity(pop_rank, seen_u, k)
        p2, r2 = precision_recall_at_k(pop_recs, truth, k)
        pop_p.append(p2); pop_r.append(r2)

    mfP, mfR = float(np.mean(mf_p)), float(np.mean(mf_r))
    popP, popR = float(np.mean(pop_p)), float(np.mean(pop_r))

    def lift(new, base):
        return (new - base) / base * 100.0 if base > 0 else float("inf")

    print(f"Users evaluated: {len(mf_p)}")
    print(f"ALS Precision@{k}:  {mfP:.4f}")
    print(f"ALS Recall@{k}:     {mfR:.4f}")
    print(f"POP Precision@{k}: {popP:.4f}")
    print(f"POP Recall@{k}:    {popR:.4f}")
    print(f"Lift vs POP (Prec@{k}): {lift(mfP, popP):.2f}%")
    print(f"Lift vs POP (Rec@{k}):  {lift(mfR, popR):.2f}%")

if __name__ == "__main__":
    main()
