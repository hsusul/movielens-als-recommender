import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix
from implicit.als import AlternatingLeastSquares

MODELS = Path("models")

def main(factors=64, reg=0.05, iterations=20, alpha=20.0, pos_thresh=4):
    train = pd.read_csv(MODELS / "train.csv")


    # FULL dims from your existing mapped indices (keeps 943 users, 1682 movies)
    n_users = int(train["u"].max()) + 1
    n_items = int(train["m"].max()) + 1

    # Keep only positive interactions, but DON'T change matrix shape
    pos = train[train["rating"] >= pos_thresh].copy()

    rows = pos["u"].to_numpy()   # users
    cols = pos["m"].to_numpy()   # items
    data = np.ones(len(pos), dtype=np.float32) * alpha

    # user_items must be (n_users, n_items)
    user_items = coo_matrix((data, (rows, cols)), shape=(n_users, n_items)).tocsr()

    model = AlternatingLeastSquares(
        factors=factors,
        regularization=reg,
        iterations=iterations
    )
    model.fit(user_items)

    np.save(MODELS / "U_als.npy", model.user_factors)  # (n_users, k)
    np.save(MODELS / "V_als.npy", model.item_factors)  # (n_items, k)

    print("ALS done.")
    print("user_factors:", model.user_factors.shape)
    print("item_factors:", model.item_factors.shape)

if __name__ == "__main__":
    main()
