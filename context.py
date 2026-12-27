"""Test shared presentation context on locally supplied fMRI pattern arrays."""
import argparse, json
import numpy as np


def centered(k):
    return k - k.mean(0) - k.mean(1, keepdims=True) + k.mean()


def context(arrays):
    rng = np.random.default_rng(1403)
    results = {}
    a, b = np.triu_indices(33, 1)
    C = np.eye(33) - 1 / 33
    for roi in ["V1", "LOC", "FG"]:
        pre = arrays[roi + "_pre"].astype(float)
        post = arrays[roi + "_post"].astype(float)
        groups = arrays[roi + "_groups"]
        n = len(pre)
        if (
            pre.shape != post.shape
            or pre.shape[:2] != (n, 33)
            or groups.shape != (n, 33)
        ):
            raise ValueError(roi)
        if not all(
            np.array_equal(np.unique(row, return_counts=True)[1], np.full(11, 3))
            for row in groups
        ):
            raise ValueError("Expected eleven triplets")
        indicators = (groups[:, a] == groups[:, b]).astype(float)
        valid = indicators.std(0) > 0
        design = centered(indicators[:, valid])
        if (design ** 2).sum() == 0:
            raise ValueError("Triplet membership must vary across observers")
        perm = rng.random((20000, n)).argsort(1)
        for phase, y in [("pre", pre), ("post", post), ("delta", post - pre)]:
            gram = C @ (y @ y.transpose(0, 2, 1)) @ C
            norm = np.sqrt(np.diagonal(gram, axis1=-2, axis2=-1).clip(1e-16))
            sim = gram[:, a, b] / (norm[:, a] * norm[:, b])
            dot = design @ centered(sim[:, valid]).T / (design ** 2).sum()
            effect = dot.trace()
            null = dot[perm, np.arange(n)].sum(1)
            results[roi + phase + "context"] = dict(
                n=n,
                pairs=int(valid.sum()),
                delta=float(effect),
                p=float((1 + (abs(null) >= abs(effect) - 1e-12).sum()) / 20001),
            )
    adj = 0
    for rank, v in enumerate(sorted(results.values(), key=lambda x: x["p"])):
        adj = max(adj, min(1, v["p"] * (len(results) - rank)))
        v["holm"] = adj
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("patterns")
    with np.load(p.parse_args().patterns, allow_pickle=False) as d:
        print(json.dumps(context(d), indent=2))
