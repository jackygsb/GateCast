"""Train one GateCast module on a class-balanced ImageNet image directory."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from model import GateCast, SPECS
from encoders import setup, gray, proxy


def prepare(root, cache, encode, side):
    files = sorted(root.glob("*/*.jpg"))
    labels = np.array([int(x.parent.name) for x in files])
    if len(files) != 100000 or not np.array_equal(
        np.bincount(labels), np.full(1000, 100)
    ):
        raise ValueError("Expected 100 photographs per class, class indices 0 to 999")
    rng = np.random.default_rng(42)
    order = rng.permutation(len(files))
    thresholds = rng.integers(50, 205, len(files))
    cache.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(files), 256):
        path = cache / f"{start:06}.pt"
        if path.exists():
            continue
        ids = order[start : start + 256]
        features = []
        targets = []
        for j in range(0, len(ids), 16 if side == 7 else 32):
            imgs = []
            for i in ids[j : j + (16 if side == 7 else 32)]:
                photo = gray(files[i])
                imgs.extend([(photo > thresholds[i]).astype("uint8") * 255, photo])
                targets.append(proxy(photo))
            z = encode(imgs).cpu()
            features.append(z.reshape(-1, 2, *z.shape[1:]))
        w = torch.tensor(np.stack(targets)).float()
        if side != 16:
            w = F.interpolate(
                w.reshape(-1, 1, 16, 16), size=(side, side), mode="area"
            ).flatten(1)
        tmp = path.with_suffix(".part")
        torch.save((torch.cat(features), w, torch.tensor(labels[ids]).long()), tmp)
        tmp.replace(path)


def train(net, cache, dest):
    blocks = sorted(cache.glob("*.pt"))
    if len(blocks) != 391:
        raise ValueError("Expected 391 feature blocks")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.0003)
    for epoch in range(3):
        for j, idx in enumerate(np.random.default_rng(epoch).permutation(len(blocks))):
            step = epoch * len(blocks) + j
            feat, w, y = torch.load(blocks[idx], weights_only=True, map_location="cpu")
            gen = torch.Generator().manual_seed(step)
            for sl in torch.randperm(len(y), generator=gen).split(64):
                if y[sl].bincount().max() * 2 > len(sl):
                    raise ValueError("No cross-class cyclic ordering exists")
                while (y[sl] == y[sl].roll(1)).any():
                    sl = sl[torch.randperm(len(sl), generator=gen)]
                x, m = feat[sl].cuda().float().unbind(1)
                t = w[sl].cuda() ** 3
                t = t / t.sum(1, keepdim=True)
                label = y[sl].cuda()
                a, b = net(x, m)
                loss = (
                    sum(
                        F.cross_entropy(net.predict_with_swap("post", "post", u), label)
                        for u in [False, True]
                    )
                    / 2
                )
                loss += (
                    F.cross_entropy(a, t)
                    + F.cross_entropy(b, t)
                    + 0.2 * (1 - F.cosine_similarity(net.post, m, dim=-1)).mean()
                )
                loss += F.softplus(-net.match_logit).mean()
                pre = net.predict_with_swap("pre", "pre").detach().softmax(1)
                net(x, m.roll(1, 0))
                neg = net.open.mean()
                loss += (
                    F.mse_loss(net.post, x)
                    + 0.5 * neg
                    + F.softplus(net.match_logit).mean()
                )
                loss += F.kl_div(
                    net.predict_with_swap("post", "post", True).log_softmax(1),
                    pre,
                    reduction="batchmean",
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
        print("Completed epoch", epoch + 1, flush=True)
    state = {
        k: v.cpu() for k, v in net.state_dict().items() if not k.startswith("head.")
    }
    with dest.open("xb") as f:
        torch.save(state, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=SPECS)
    p.add_argument("images", type=Path)
    p.add_argument("backbones", type=Path)
    p.add_argument("workspace", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    path = args.workspace / args.family
    dest = path / f"seed_{args.seed}.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(args.seed)
    head, encode = setup(args.family, args.backbones)
    prepare(args.images, path / "features", encode, SPECS[args.family][1])
    if not (args.family == "dinov2" and args.seed == 0):
        torch.manual_seed(args.seed)
    net = GateCast(head, *SPECS[args.family]).cuda()
    train(net, path / "features", dest)
