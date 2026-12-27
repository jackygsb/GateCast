"""Score ordered image pairs using a frozen GateCast checkpoint."""
from pathlib import Path
import argparse, json, csv
import torch
import numpy as np
from scipy.stats import binomtest
from model import Anchor, native, load_memory, SPECS


def acc(p):
    return float(100 * np.mean(p))


def top(pred):
    return pred.argmax(-1).cpu().numpy()


def mc(a, b):
    d = a - b
    l = int(sum(d > 0))
    r = int(sum(d < 0))
    return [l, r, binomtest(l, l + r).pvalue if l + r else 1.0]


def batch(encode, imgs):
    return torch.cat([encode(imgs[i : i + 32]).cpu() for i in range(0, len(imgs), 32)])


@torch.no_grad()
def behavior(net, data, mask):
    def correct(p):
        return mask[np.arange(len(mask)), p].astype(int)

    x, m = [data[k].cuda().float() for k in ["x", "m"]]
    net(x, m)
    out = dict(
        no_memory=acc(correct(top(native(net.head, x)))),
        gray=acc(correct(top(native(net.head, m)))),
        matched_gate=net.open.mean().item(),
    )
    for u in [0, 1]:
        v = {
            z + "_" + w: correct(top(net.predict_with_swap(z, w, u)))
            for z in ["pre", "post"]
            for w in net.maps
        }
        r = {k: acc(a) for k, a in v.items()}
        total = r["post_post"] - r["pre_pre"]
        what = ((r["post_pre"] - r["pre_pre"]) + (r["post_post"] - r["pre_post"])) / 2
        r["what_pct"] = 100 * what / total if total else None
        r["where_pct"] = 100 * (total - what) / total if total else None
        r["mcnemar"] = {
            a + " vs " + b: mc(v[a], v[b])
            for a, b in [
                ("post_pre", "pre_pre"),
                ("pre_post", "pre_pre"),
                ("post_post", "post_pre"),
                ("post_post", "pre_post"),
            ]
        }
        out[["frozen", "updated"][u]] = r
    net(x, m.roll(1, 0))
    out["unrelated_gate"] = net.open.mean().item()
    d = np.roll(mask, 1, axis=0)
    ids = (mask.sum(1) > 0) & (d.sum(1) > 0) & ((mask * d).sum(1) == 0)
    for u, k in enumerate(["frozen", "updated"]):
        p = top(net.predict_with_swap("post", "post", u))
        for label, v in [("true", correct(p)), ("leak", d[np.arange(len(mask)), p])]:
            out[k]["unrelated_" + label] = acc(v)
            out[k]["disjoint_" + label] = acc(v[ids]) if ids.any() else None
    return out


@torch.no_grad()
def decomposition(net, x, m, mask):
    """Decompose the patch delta under fixed post-exposure readout weights."""
    net(x, m)
    z = net.post
    delta = z[:, 1:] - x[:, 1:]
    shared = delta.mean(1, keepdim=True)
    w = net.maps["post"]

    def score(global_token, patches, weights):
        pooled = (patches * weights.unsqueeze(-1)).sum(1)
        pred = top(net.head(torch.cat([global_token, pooled], 1)))
        return acc(mask[np.arange(len(mask)), pred])

    result = {}
    for key, cls, patch in [
        ("full", z[:, 0], z[:, 1:]),
        ("global_only", z[:, 0], x[:, 1:]),
        ("shared_plus_global", z[:, 0], x[:, 1:] + shared),
        ("local_only", x[:, 0], x[:, 1:] + (delta - shared)),
        ("both_patch_components", x[:, 0], z[:, 1:]),
        ("weights_only", x[:, 0], x[:, 1:]),
    ]:
        result[key] = score(cls, patch, w)
    broken = []
    weight_only = []
    for _ in range(5):
        idx = torch.randperm(m.shape[1] - 1, device=m.device)
        net(x, torch.cat([m[:, :1], m[:, 1:][:, idx]], 1))
        broken.append(score(net.post[:, 0], net.post[:, 1:], w))
        weight_only.append(score(z[:, 0], z[:, 1:], net.maps["post"]))
    result["shuffled_correspondence"] = float(np.mean(broken))
    result["shuffled_weights"] = float(np.mean(weight_only))
    return result


@torch.no_grad()
def episodic(net, x, m, mask):
    def correct(p):
        return mask[np.arange(len(mask)), p]

    # bank axis batched; concatenate all match logits before retrieval. No target labels used to select a cue.
    n = len(x)
    scores = []
    reps = []
    for j in range(n):
        q = x[j : j + 1].expand(n, -1, -1)
        net(q, m)
        scores.append(net.match_logit.flatten())
        reps.append(
            torch.cat(
                [
                    net.post[:, 0],
                    (net.post[:, 1:] * net.maps["post"][:, :, None]).sum(1),
                ],
                1,
            )
        )
    logits = torch.stack(scores)
    z = torch.stack(reps)
    ii = torch.arange(n, device=x.device)
    rng = np.random.default_rng(2026)
    order = torch.tensor(
        np.stack([rng.permutation(np.delete(np.arange(n), j)) for j in range(n)]),
        device=x.device,
    )
    if isinstance(net.head, Anchor):
        net.head.anchor = (
            x[:, 0] if getattr(net.head, "avg", False) else x[:, 1:].mean(1)
        )
    res = {}
    for k in [1, 4, 16, 64, 219]:
        if k > n:
            continue
        ind = torch.cat([ii[:, None], order[:, : k - 1]], 1).sort(1).values
        a = logits.gather(1, ind)
        winner = ind[ii, a.argmax(1)]
        soft = (z[ii[:, None], ind] * a.softmax(1)[:, :, None]).sum(1)
        res[str(k)] = dict(
            precision=acc((winner == ii).cpu().numpy()),
            hard=acc(correct(top(net.head(z[ii, winner])))),
            soft=acc(correct(top(net.head(soft)))),
            selected=winner.tolist(),
        )
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=SPECS)
    p.add_argument("backbones", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--bank", action="store_true")
    args = p.parse_args()
    from encoders import setup, gray

    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        raise ValueError("Provide at least two image pairs")
    mask = np.zeros((len(rows), 1000), dtype=int)
    for i, row in enumerate(rows):
        for c in row["classes"].split():
            if not 0 <= int(c) < 1000:
                raise ValueError(c)
            mask[i, int(c)] = 1
    head, encode = setup(args.family, args.backbones)
    net = load_memory(head, args.family, args.checkpoint, "cuda")
    data = {
        key: batch(encode, [gray(args.manifest.parent / row[col]) for row in rows])
        for key, col in [("x", "mooney"), ("m", "gray")]
    }
    out = behavior(net, data, mask)
    torch.manual_seed(11)
    out["interventions"] = decomposition(
        net, data["x"].cuda().float(), data["m"].cuda().float(), mask
    )
    if args.bank:
        out["bank"] = episodic(
            net, data["x"].cuda().float(), data["m"].cuda().float(), mask
        )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
