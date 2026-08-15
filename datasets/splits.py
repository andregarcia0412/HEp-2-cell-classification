import numpy as np
from sklearn.model_selection import train_test_split

BLOCKS_PER_CLASS = 20


def block_split(paths, labels, val_size=0.15, test_size=0.15, seed=42):
    rng = np.random.default_rng(seed)
    n_test = round(test_size * BLOCKS_PER_CLASS)
    n_val = round(val_size * BLOCKS_PER_CLASS)

    parts = {"train": [], "val": [], "test": []}
    for label in sorted(set(labels)):
        idx = [i for i, lab in enumerate(labels) if lab == label]
        idx.sort(key=lambda i: int(paths[i].stem))
        blocks = np.array_split(np.array(idx), BLOCKS_PER_CLASS)

        for rank, block in enumerate(rng.permutation(BLOCKS_PER_CLASS)):
            part = (
                "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
            )
            parts[part].extend(blocks[block].tolist())

    return parts["train"], parts["val"], parts["test"]


def random_split(_paths, labels, val_size=0.15, test_size=0.15, seed=42):
    labels = np.asarray(labels)
    train, test = train_test_split(
        np.arange(len(labels)), test_size=test_size, stratify=labels, random_state=seed
    )
    train, val = train_test_split(
        train,
        test_size=val_size / (1 - test_size),
        stratify=labels[train],
        random_state=seed,
    )
    return train.tolist(), val.tolist(), test.tolist()
