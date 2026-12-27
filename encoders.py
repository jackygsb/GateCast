"""Frozen visual encoders and native ImageNet classifiers."""
import argparse, hashlib, json
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2ForImageClassification, CLIPModel, CLIPTokenizer
from safetensors.torch import load_file
import timm
from model import Anchor, ClipHead, SPECS
from PIL import Image, ImageOps
import cv2


def gray(p):
    with Image.open(p) as im:
        return np.array(
            ImageOps.fit(im.convert("L"), (224, 224), Image.Resampling.BICUBIC)
        )


def proxy(a):
    # spectral residual saliency independent of DINO
    x = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(x)
    s = np.log(abs(f) + 1e-6)
    w = abs(np.fft.ifft2(np.exp(s - cv2.blur(s, (3, 3)) + 1j * np.angle(f)))) ** 2
    w = cv2.resize(
        cv2.GaussianBlur(w, (9, 9), 2), (16, 16), interpolation=cv2.INTER_AREA
    )
    return ((w + 1e-12) / (w + 1e-12).sum()).flatten()


def cornet(G):
    assert (
        hashlib.sha256((G / "cornet.pth").read_bytes())
        .hexdigest()
        .startswith("1d3f7974")
    )
    with torch.serialization.safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
            type(np.dtype("int64")),
        ]
    ):
        a = torch.load(G / "cornet.pth", weights_only=True, map_location="cpu")
    d = {k[7:]: v.cuda() for k, v in a["state_dict"].items()}
    head = nn.Linear(512, 1000)
    head.load_state_dict({k.split(".")[-1]: v for k, v in d.items() if "decoder" in k})

    def conv(x, k, s=1):
        w = d[k + ".weight"]
        return F.conv2d(x, w, stride=s, padding=w.size(2) // 2)

    def bn(x, k):
        return F.batch_norm(
            x,
            d[k + ".running_mean"],
            d[k + ".running_var"],
            d[k + ".weight"],
            d[k + ".bias"],
        )

    def run(x):
        x = F.max_pool2d(bn(conv(x, "V1.conv1", 2), "V1.norm1").relu(), 3, 2, 1)
        x = bn(conv(x, "V1.conv2"), "V1.norm2").relu()
        for b, n in [("V2.", 2), ("V4.", 4), ("IT.", 2)]:
            x = conv(x, b + "conv_input")
            for t in range(n):
                skip = x if t else bn(conv(x, b + "skip", 2), b + "norm_skip")
                for l in [1, 2, 3]:
                    x = bn(
                        conv(x, b + "conv" + str(l), 2 if l == 2 and not t else 1),
                        b + f"norm{l}_{t}",
                    )
                    if l < 3:
                        x = x.relu()
                x = (x + skip).relu()
        return x

    return run, head


def setupcnn(name, G, dim):
    if name == "cornet":
        fn, fc = cornet(G)
    else:
        back = timm.create_model("convnext_base", pretrained=False)
        back.load_state_dict(load_file(str(G / "conv.safetensors")))
        back.cuda().eval().requires_grad_(False)
        fn = back.forward_features
        fc = nn.Sequential(
            back.head.norm
            if isinstance(back.head.norm, nn.LayerNorm)
            and type(back.head.norm) == nn.LayerNorm
            else nn.LayerNorm(1024, eps=back.head.norm.eps),
            back.head.fc,
        )
        fc[0].load_state_dict(back.head.norm.state_dict())
    head = Anchor(fc).cuda().eval().requires_grad_(False)
    head.avg = True

    @torch.no_grad()
    def encode(imgs):
        x = torch.tensor(np.stack(imgs), device="cuda").float()[:, None] / 255
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.autocast("cuda", dtype=torch.float16):
            p = fn(x).flatten(2).transpose(1, 2)
        assert p.shape[1:] == (49, dim) and torch.isfinite(p).all()
        return torch.cat([p.mean(1, keepdim=True), p], 1).half()

    return head, encode


def setup(name, root):
    """Return a frozen readout and a callable producing [batch, 1+patches, channels]."""
    W = Path(root)
    B = W / "dinov2"
    if name in ("cornet", "convnext"):
        return setupcnn(name, W, SPECS[name][0])
    mean = [0.485, 0.456, 0.406]
    sd = [0.229, 0.224, 0.225]
    if name == "dinov2":
        back = Dinov2ForImageClassification.from_pretrained(
            str(B), local_files_only=True
        )
        fn = lambda x: back.dinov2(x).last_hidden_state
        head = back.classifier
    elif name == "clip":
        p = W / "openai/clip-vit-base-patch16"
        back = (
            CLIPModel.from_pretrained(str(p), local_files_only=True)
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        tok = CLIPTokenizer.from_pretrained(str(p), local_files_only=True)
        labels = json.loads((B / "config.json").read_text(encoding="utf8"))["id2label"]
        prompt = [
            "a photo of a " + labels[str(i)].split(",")[0] + "." for i in range(1000)
        ]
        text = torch.cat(
            [
                back.get_text_features(
                    **tok(prompt[i : i + 64], return_tensors="pt", padding=True).to(
                        "cuda"
                    )
                )
                for i in range(0, 1000, 64)
            ]
        )
        head = Anchor(ClipHead(back, F.normalize(text, dim=1)))
        fn = lambda x: back.vision_model.post_layernorm(
            back.vision_model(x).last_hidden_state
        )
        mean = [0.48145466, 0.4578275, 0.40821073]
        sd = [0.26862954, 0.26130258, 0.27577711]
    elif name == "mae":
        back = timm.create_model(
            "vit_base_patch16_224", global_pool="avg", pretrained=False
        )
        with torch.serialization.safe_globals([argparse.Namespace]):
            state = torch.load(W / "mae.pth", map_location="cpu", weights_only=True)[
                "model"
            ]
        back.load_state_dict(state, strict=True)
        fn = lambda x: back.forward_features(x)
        head = Anchor(nn.Sequential(back.fc_norm, back.head))
        head.avg = True
    elif name == "vit":
        back = timm.create_model("vit_base_patch16_224", pretrained=False)
        back.load_state_dict(
            load_file(
                str(W / "timm/vit_base_patch16_224.augreg_in1k/model.safetensors")
            )
        )
        fn = lambda x: back.forward_features(x)
        head = Anchor(back.head)
        mean = sd = [0.5] * 3
    else:
        raise ValueError(name)
    back.cuda().requires_grad_(False).eval()
    head.cuda().requires_grad_(False).eval()

    @torch.no_grad()
    def encode(imgs):
        batch = torch.tensor(np.stack(imgs), device="cuda").float()[:, None] / 255
        batch = (
            batch - batch.new_tensor(mean)[None, :, None, None]
        ) / batch.new_tensor(sd)[None, :, None, None]
        with torch.autocast("cuda", dtype=torch.float16):
            z = fn(batch)
        assert torch.isfinite(z).all()
        return z.half()

    return head, encode
