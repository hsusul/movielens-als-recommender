import json
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

MODELS = Path("models")
DATA_DIR = Path("data/ml-100k")


@st.cache_data
def load_titles():
    # u.item: movie_id | title | release_date | ... (pipe separated)
    cols = ["movie_id", "title"] + [f"c{i}" for i in range(22)]
    df = pd.read_csv(DATA_DIR / "u.item", sep="|", names=cols, encoding="latin-1")
    return df[["movie_id", "title"]]


@st.cache_data
def load_mappings():
    with open(MODELS / "mappings.json", "r") as f:
        mp = json.load(f)
    m2i = {int(k): int(v) for k, v in mp["m2i"].items()}
    i2m = {int(k): int(v) for k, v in mp["i2m"].items()}
    return m2i, i2m


@st.cache_data
def load_train():
    return pd.read_csv(MODELS / "train.csv")


@st.cache_resource
def load_model():
    # ALS item factors (n_items, k)
    V = np.load(MODELS / "V_als.npy")
    return V


def top_k_recs_from_likes(liked_item_idxs, V, k=10):
    # pseudo-user = average of liked movie embeddings
    u_pseudo = V[liked_item_idxs].mean(axis=0)
    scores = V @ u_pseudo
    scores[liked_item_idxs] = -1e9  # don't recommend picked movies
    top = np.argsort(-scores)[:k]
    return top.tolist(), u_pseudo


def cosine_sim_matrix(V, u_vec):
    u_norm = np.linalg.norm(u_vec) + 1e-12
    V_norm = np.linalg.norm(V, axis=1) + 1e-12
    return (V @ u_vec) / (V_norm * u_norm)  # (n_items,)


def build_rec_table(rec_item_idxs, taste_vec, V, i2m, titles_df):
    title_by_id = dict(zip(titles_df["movie_id"], titles_df["title"]))

    sims_all = cosine_sim_matrix(V, taste_vec)
    sims = sims_all[rec_item_idxs]

    # rescale sims within the rec list -> 0..100 match %
    s_min, s_max = float(np.min(sims)), float(np.max(sims))
    if abs(s_max - s_min) < 1e-12:
        match_pct = np.full(len(sims), 100.0)
    else:
        match_pct = 100.0 * (sims - s_min) / (s_max - s_min)

    movie_ids = [i2m[int(mi)] for mi in rec_item_idxs]
    df = pd.DataFrame({
        "Match %": np.round(match_pct, 1),
        "title": [title_by_id.get(mid, str(mid)) for mid in movie_ids],
        "movie_id": movie_ids,
    })

    # sort descending by match
    df = df.sort_values("Match %", ascending=False).reset_index(drop=True)
    return df


def main():
    st.title("MovieLens 100K Recommender (ALS)")

    titles = load_titles()
    title_by_id = dict(zip(titles["movie_id"], titles["title"]))
    m2i, i2m = load_mappings()
    train = load_train()
    V = load_model()

    # =========================
    # 1) Overall most-liked
    # =========================
    st.header("Overall Most-Liked Movies")

    col1, col2 = st.columns([1, 1])
    with col1:
        min_n = st.slider("Minimum number of ratings", 10, 200, 50, step=10)
    with col2:
        top_n = st.slider("How many to show", 10, 50, 25, step=5)

    # top by avg rating with minimum count (avoid 1-rating noise)
    top = (
        train.groupby("m")
        .agg(avg_rating=("rating", "mean"), num_ratings=("rating", "count"))
        .reset_index()
    )
    top = top[top["num_ratings"] >= min_n].copy()
    top["movie_id"] = top["m"].map(lambda mi: i2m[int(mi)])
    top["title"] = top["movie_id"].map(title_by_id)
    top = top.sort_values(["avg_rating", "num_ratings"], ascending=False).head(top_n)

    st.dataframe(
        top[["title", "avg_rating", "num_ratings"]],
        use_container_width=True
    )

    st.divider()

    # =========================
    # 2) Pick movies you like
    # =========================
    st.header("Pick 3–10 Movies You Like")

    # make selectable options; search is built into multiselect
    options = [f"{title} ({mid})" for mid, title in title_by_id.items()]
    options.sort()

    picked = st.multiselect(
        "Start typing to search titles",
        options,
        default=[],
    )

    liked_movie_ids = [int(s.split("(")[-1].strip(")")) for s in picked]
    liked_item_idxs = [m2i[mid] for mid in liked_movie_ids if mid in m2i]

    if len(liked_item_idxs) < 3:
        st.info("Select at least 3 movies to generate recommendations.")
        return

    picked_df = pd.DataFrame({"movie_id": liked_movie_ids})
    picked_df["title"] = picked_df["movie_id"].map(title_by_id)
    st.subheader("Your selected movies")
    st.table(picked_df[["title", "movie_id"]])

    st.divider()

    # =========================
    # 3) Recommendations + Match %
    # =========================
    st.header("Your Recommendations")

    rec_item_idxs, taste_vec = top_k_recs_from_likes(liked_item_idxs, V, k=10)
    rec_df = build_rec_table(rec_item_idxs, taste_vec, V, i2m, titles)

    st.table(rec_df)

    st.caption("Match % is a relative similarity score within this top-10 list (not a probability).")


if __name__ == "__main__":
    main()
