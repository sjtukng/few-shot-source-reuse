"""Independent implementation of the HOSO-Adapter paired comparison."""
import hashlib
import json
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def encode(manifest, expected):
    checkpoint = Path.home() / ".cache/clip/RN50.pt"
    model, preprocess = clip.load(str(checkpoint), device="cuda")
    model.eval()
    classes = manifest["classes"]
    text = model.encode_text(clip.tokenize(["a photo of a " + name + "." for name in classes]).cuda())
    text = F.normalize(text.float())
    rows = {"support": [], "query": []}
    for name in classes:
        for role in rows:
            for item in manifest["panels"][name][role]:
                path = Path("images") / item["file"]
                assert sha(path) == expected[str(item["id"])]
                with Image.open(path) as image:
                    rows[role].extend(preprocess(image.crop(box)) for box in item["boxes"][:2 if role == "support" else 1])
    support, query = [
        torch.cat([model.encode_image(batch.cuda()).float() for batch in torch.stack(rows[role]).split(64)])
        for role in rows
    ]
    print("Encoded support and query crops:", len(support), len(query), "checkpoint:", sha(checkpoint), flush=True)
    return support.reshape(5, 36, 2, -1), query.reshape(5, 48, -1), text, model.logit_scale.float().exp().item(), sha(checkpoint)


def blend(inputs, w1, w2, alpha, text, scale):
    adapted = (inputs @ w1).relu().matmul(w2).relu()
    out = (1 - alpha) * inputs + alpha * adapted
    return scale * F.normalize(out, dim=-1) @ text.T


def alpha_of(logit):
    return (.1 + .8 * logit.sigmoid())[:, None, None]


def initialize(seeds, dim, device):
    params1, params2 = [], []
    for seed in seeds:
        rng = torch.Generator().manual_seed(seed)
        params1.extend([torch.empty(dim, dim//4).uniform_(-dim**-.5, dim**-.5, generator=rng)] * 2)
        params2.extend([torch.empty(dim//4, dim).uniform_(-(dim//4)**-.5, (dim//4)**-.5, generator=rng)] * 2)
    return [torch.stack(m).to(device).requires_grad_() for m in (params1, params2)]


def fits(train, inner, val, query, text, scale, seeds, epochs=200):
    """Each adjacent pair starts at identical weights and has a shared adapter-training set."""
    batch, _, dim = train.shape
    w1, w2 = initialize(seeds, dim, train.device)
    logit = torch.zeros(batch, device=train.device, requires_grad=True)
    adapter = torch.optim.SGD([w1, w2], lr=.002, momentum=.9, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(adapter, T_max=epochs)
    ratio = torch.optim.SGD([logit], lr=.1)
    labels = torch.arange(5, device=train.device)
    y_train = labels.repeat_interleave(4).repeat(batch)
    y_inner = labels.repeat(batch)
    for _ in range(epochs):
        adapter.zero_grad(set_to_none=True)
        prediction = blend(train, w1, w2, alpha_of(logit.detach()), text, scale)
        (F.cross_entropy(prediction.reshape(-1, 5), y_train, reduction="sum") / 20).backward()
        adapter.step()
        ratio.zero_grad(set_to_none=True)
        inner_pred = blend(inner, w1.detach(), w2.detach(), alpha_of(logit), text, scale)
        (F.cross_entropy(inner_pred.reshape(-1, 5), y_inner, reduction="sum") / 5).backward()
        ratio.step()
        scheduler.step()
    with torch.no_grad():
        alpha = alpha_of(logit)
        outer = blend(val, w1, w2, alpha, text, scale).argmax(-1)
        fresh = blend(query, w1, w2, alpha, text, scale).argmax(-1)
        return [a.cpu().numpy() for a in (outer, fresh, alpha.flatten())]


def packet(shared, inner, inputs):
    from torch import softmax

    x, base, last = (F.normalize(z, dim=-1) for z in (inputs, shared, inner))
    cos = x @ base.transpose(-1, -2)
    affin = (20 * cos.reshape(len(x), x.shape[1], 5, 2, 2)).exp().mean(-1).log()
    score = softmax(affin, dim=2).sum(-1)
    score += softmax(20 * (x @ last.transpose(-1, -2)), dim=-1)
    return score.argmax(-1).cpu().numpy()


def smoke():
    gen = torch.Generator().manual_seed(321)
    # Identical cache implies identical fitted predictions and alpha.
    train, inner, val = [torch.randn(1, n, 16, generator=gen).expand(2, -1, -1).contiguous() for n in (20, 5, 5)]
    query = torch.randn(24, 16, generator=gen)
    text = F.normalize(torch.randn(5, 16, generator=gen))
    outer, fresh, alpha = fits(train, inner, val, query, text, 10, [2], epochs=4)
    np.testing.assert_array_equal(outer[0], outer[1])
    np.testing.assert_array_equal(fresh[0], fresh[1])
    np.testing.assert_array_equal(alpha[0], alpha[1])
    assert abs(alpha[0] - .5) > 1e-6


def run():
    manifest = json.loads(Path("coco_manifest.json").read_text())
    expected = json.loads(Path("image_hashes.json").read_text())
    support, query, text, scale, checkpoint_sha = encode(manifest, expected)
    query = query.reshape(240, -1)
    metadata = [(e, h, v) for e in range(64) for h in range(4) for v in range(2)]
    outputs = [[] for _ in range(5)]
    selected_class = torch.arange(5, device="cuda")[:, None]
    for index in range(0, len(metadata), 32):
        train, inner, validation, seeds = [], [], [], []
        for e, h, v in metadata[index:index+32]:
            p = (h + 1) % 4
            origins = torch.tensor(manifest["episodes"][e], device="cuda")
            assert all(len(set(row)) == 4 for row in manifest["episodes"][e])
            shapes = support[selected_class, origins]
            shared = shapes[:, [q for q in range(4) if q not in (h, p)]].reshape(20, -1)
            held = shapes[:, h, v]
            for slot in (h, p):
                train.append(shared)
                validation.append(held)
                inner.append(shapes[:, slot, 1-v])
            seeds.append(701939 + e*8 + h*2 + v)
        train, inner, validation = (torch.stack(m) for m in (train, inner, validation))
        values = fits(train, inner, validation, query, text, scale, seeds)
        values.extend([packet(train, inner, validation), packet(train, inner, query[None].expand(len(train), -1, -1))])
        for out, value in zip(outputs, values):
            out.append(value)
        print("Folds complete:", index+len(seeds), flush=True)
    outer, fresh, alpha, ref_outer, ref_fresh = [np.concatenate(x) for x in outputs]
    np.savez_compressed("predictions.npz",
                        adapter_val=outer.reshape(64, 8, 2, 5), adapter_query=fresh.reshape(64, 8, 2, 240),
                        alpha=alpha.reshape(64, 8, 2), packet_val=ref_outer.reshape(64, 8, 2, 5),
                        packet_query=ref_fresh.reshape(64, 8, 2, 240),
                        query_labels=np.repeat(np.arange(5), 48), val_labels=np.arange(5),
                        manifest_sha=sha("coco_manifest.json"), images_sha=sha("image_hashes.json"),
                        checkpoint_sha=checkpoint_sha, logit_scale=scale)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    smoke()
    if "--smoke" not in sys.argv:
        run()
