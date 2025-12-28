import numpy as np
from pathlib import Path
from annoy import AnnoyIndex

MODELS = Path("models")

def main(metric="angular", n_trees=50):
    V = np.load(MODELS / "V.npy")
    dim = V.shape[1]

    index = AnnoyIndex(dim, metric)
    for i in range(V.shape[0]):
        index.add_item(i, V[i].tolist())

    index.build(n_trees)
    index.save(str(MODELS / "movies.ann"))
    print("Saved Annoy index to models/movies.ann")

if __name__ == "__main__":
    main()
