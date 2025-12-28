import json
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/ml-100k")
OUT_DIR = Path("models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main(test_frac: float = 0.2):
    ratings = pd.read_csv(
        DATA_DIR / "u.data",
        sep="\t",
        names=["user_id", "item_id", "rating", "ts"],
        engine="python",
    )

    # mappings
    user_ids = sorted(ratings["user_id"].unique())
    item_ids = sorted(ratings["item_id"].unique())
    u2i = {u: i for i, u in enumerate(user_ids)}
    m2i = {m: i for i, m in enumerate(item_ids)}

    ratings["u"] = ratings["user_id"].map(u2i)
    ratings["m"] = ratings["item_id"].map(m2i)

    # time split per user: last test_frac as test
    train_rows = []
    test_rows = []
    for u, grp in ratings.sort_values("ts").groupby("u"):
        n = len(grp)
        cut = max(1, int((1 - test_frac) * n))
        train_rows.append(grp.iloc[:cut])
        test_rows.append(grp.iloc[cut:])

    train = pd.concat(train_rows, ignore_index=True)
    test = pd.concat(test_rows, ignore_index=True)

    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)



    with open(OUT_DIR / "mappings.json", "w") as f:
        json.dump(
            {
                "u2i": {int(k): int(v) for k, v in u2i.items()},
                "m2i": {int(k): int(v) for k, v in m2i.items()},
                "i2m": {int(v): int(k) for k, v in m2i.items()},
            },
            f
        )


    print(f"Users={len(user_ids)}, Movies={len(item_ids)}")
    print(f"Train={len(train)}, Test={len(test)}")

if __name__ == "__main__":
    main()
