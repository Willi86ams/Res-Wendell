"""Small multiscale masked autoencoder and the original CIFAR-10 training protocol."""

import hashlib
import math
import tarfile
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHIVE = "cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
URL = "https://cave.cs.toronto.edu/kriz/" + ARCHIVE
EPS = 1e-6


def get_data(folder, device):
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / ARCHIVE

    def valid(p):
        if not p.is_file():
            return False
        with p.open("rb") as stream:
            return hashlib.file_digest(stream, "md5").hexdigest() == MD5

    if not f.exists():
        tmp = f.with_suffix(".part")
        print("Downloading CIFAR-10 binary from the University of Toronto", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        if not valid(tmp):
            raise ValueError("CIFAR binary checksum mismatch")
        tmp.replace(f)
    if not valid(f):
        raise ValueError(f"Invalid or incomplete archive: {f}")
    with tarfile.open(f, "r:gz") as tar:

        def read(name):
            raw = tar.extractfile("cifar-10-batches-bin/" + name + ".bin").read()
            return np.frombuffer(raw, np.uint8).reshape(10000, 3073)

        dat = np.concatenate([read(f"data_batch_{i}") for i in range(1, 6)])
        rng = np.random.default_rng(20261227)
        idx = np.stack([rng.permutation(np.flatnonzero(dat[:, 0] == c)) for c in range(10)])
        train = dat[idx[:, 500:].T.flatten()]
        val = dat[idx[:, :500].T.flatten()]

    def pack(rows):
        return (
            torch.as_tensor(rows[:, 1:].copy(), device=device).view(-1, 3, 32, 32),
            torch.as_tensor(rows[:, 0].copy(), device=device, dtype=torch.long),
        )

    return pack(train), pack(val)


def prefix(lo):
    # The 24 sublayers come in attention/MLP pairs. B reverses the block order.
    a = np.linspace(1.0, lo, 24).reshape(12, 2)
    return {k: np.r_[1.0, np.cumprod(v)] for k, v in {"A": a, "B": a[::-1]}.items()}


def positions(d):
    y, x = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    w = 10000 ** (-torch.arange(d // 4) / (d // 4))
    p = torch.cat(
        [fun(c.flatten()[:, None] * w) for c in [x, y] for fun in [torch.sin, torch.cos]], -1
    )
    return F.pad(p, (0, 0, 1, 0)).unsqueeze(0)


def patchify(x):
    return x.reshape(-1, 3, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(-1, 64, 48)


def targets(x):
    return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, keepdim=True) + EPS)


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Layer(nn.Module):
    def __init__(self, d, heads, attn, a=1.0, b=1.0, eps=EPS):
        super().__init__()
        self.a, self.b, self.heads, self.attn = a, b, heads, attn
        self.ln = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, d * (3 if attn else 4))
        self.down = zero(nn.Linear(d if attn else d * 4, d))

    def forward(self, x):
        n, t, d = x.shape
        h = self.up(self.ln(x))
        if self.attn:
            q, k, v = (
                h.view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
            )
            h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        else:
            h = F.gelu(h)
        f = self.down(h)
        v = x * self.a if self.a != 1 else x
        w = f * self.b if self.b != 1 else f
        return v + w


class Fusion(nn.Module):
    def __init__(self, d, z):
        super().__init__()
        self.mask = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.mix = nn.Sequential(nn.Linear(d + z, z), nn.SiLU(), zero(nn.Linear(z, z)))

    def forward(self, x, h, restore):
        b, t, d = h.shape
        values = torch.cat([h[:, 1:], self.mask.expand(b, 65 - t, d)], 1)
        ordered = values.gather(1, restore[..., None].expand(-1, -1, d))
        return x + self.mix(torch.cat([torch.cat([h[:, :1], ordered], 1), x], -1))


class MAE(nn.Module):
    """The first and third letters select the write and decoder gain schedules."""

    def __init__(self, cell="AAA", lo=0.6, d=192, z=128):
        super().__init__()
        p = prefix(lo)
        u, e, g = [p[c] for c in cell]
        q = p["A"]
        self.cell = cell
        self.embed = nn.Linear(48, d)
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.register_buffer("pos", positions(d))
        self.layers = nn.ModuleList(
            [
                Layer(
                    d,
                    3,
                    j % 2 == 0,
                    float(q[j + 1] / q[j]),
                    float(q[j + 1] / u[j + 1]),
                    float(EPS * (q[j] / e[j]) ** 2),
                )
                for j in range(24)
            ]
        )
        self.gains = [float(g[i] / q[i]) for i in range(4, 25, 4)]
        self.fusions = nn.ModuleList([Fusion(d, z) for _ in range(6)])
        self.dec_cls = nn.Parameter(0.02 * torch.randn(1, 1, z))
        self.register_buffer("dec_pos", positions(z))
        self.dec_embed = nn.Linear(z, z)
        self.decoder = nn.ModuleList(
            [nn.Sequential(Layer(z, 4, True), Layer(z, 4, False)) for _ in range(6)]
        )
        self.head = nn.Sequential(nn.LayerNorm(z, eps=EPS), zero(nn.Linear(z, 48)))

    def encode(self, x, keep=None):
        h = self.embed(x) + self.pos[:, 1:]
        if keep is not None:
            h = h.gather(1, keep[..., None].expand(-1, -1, h.shape[-1]))
        h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)
        taps = []
        for j, layer in enumerate(self.layers):
            h = layer(h)
            if j % 4 == 3:
                g = self.gains[len(taps)]
                taps.append(h if g == 1 else h * g)
        return taps

    def decode(self, taps, restore):
        h = self.dec_embed(torch.cat([self.dec_cls, self.dec_pos[:, 1:]], 1)).expand(
            len(restore), -1, -1
        )
        for i, tap in enumerate(reversed(taps)):
            h = self.decoder[i](self.fusions[i](h, tap, restore))
        return self.head(h)[:, 1:].float()

    def forward(self, x, shuffle):
        inv = shuffle.argsort(1)
        pred = self.decode(self.encode(x, shuffle[:, :16]), inv)
        err = (pred - targets(x)).square().mean(-1)
        return err.gather(1, shuffle[:, 16:]).mean()


def gen(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def mask(n, device, rng):
    return torch.rand(n, 64, device=device, generator=rng).argsort(1)


def inputs(x, rng=None):
    h = x.float() * (1 / 127.5) - 1
    if rng is not None:
        flips = torch.rand(len(h), 1, 1, 1, device=x.device, generator=rng) < 0.5
        h = torch.where(flips, h.flip(3), h)
    return patchify(h)


def training_epoch(model, opt, images, seed, epoch):
    dev = images.device
    model.train()
    rng = gen(dev, seed * 1000000 + epoch)
    order = torch.randperm(len(images), generator=rng, device=dev)
    n = len(images) // 256
    for i in range(n):
        step = (epoch - 1) * n + i + 1
        warm = 5 * n
        phase = max(0, step - warm - 1) / (50 * n - warm - 1)
        opt.param_groups[0]["lr"] = 0.00015 * (
            step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * phase))
        )
        x = inputs(images[order[i * 256 : (i + 1) * 256]], rng)
        shuffle = mask(len(x), dev, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, shuffle)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite training loss")
    return float(loss.detach())


def fit(images, cell, seed, cache):
    path = cache / f"{seed}_{cell}.pt"
    torch.manual_seed(seed)
    net = MAE(cell).to(images.device)
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=images.device, weights_only=True))
        return net.eval()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00015, weight_decay=0.05, betas=(0.9, 0.95), fused=True
    )
    for epoch in range(1, 51):
        last_loss = training_epoch(net, opt, images, seed, epoch)
        if epoch % 5 == 0:
            print(seed, cell, epoch, last_loss, flush=True)
    tmp = path.with_suffix(".part")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)
    return net.eval()
