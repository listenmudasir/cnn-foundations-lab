"""Rebuild the lab's embedded CNN from the NIST EMNIST ByClass training split.

Run from the repository root. See README for data layout and requirements.
The test split is never opened here.
"""
import argparse
import base64
import gzip
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

LABELS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+−÷=<>'
# Multiplication and X share a shape. The final output learns a few negatives.
SIGNS = {
    '+': [[(10, 50), (90, 50)], [(50, 10), (50, 90)]],
    '−': [[(10, 50), (90, 50)]],
    '÷': [[(10, 50), (90, 50)], [(50, 23)], [(50, 77)]],
    '=': [[(10, 33), (90, 33)], [(10, 67), (90, 67)]],
    '<': [[(77, 10), (22, 50), (77, 90)]],
    '>': [[(22, 10), (77, 50), (22, 90)]],
    'X': [[(12, 10), (88, 90)], [(12, 90), (88, 10)]],
}


def prepare(img):
    """Match the browser's 15-pixel bounding box and centre of mass."""
    x, y, w, h = cv2.boundingRect((img > 81).astype('uint8'))
    out = np.zeros((20, 20), np.uint8)
    if not w or not h:
        return out
    k = 15 / max(w, h)
    size = (max(1, int(w*k + .5)), max(1, int(h*k + .5)))
    patch = cv2.resize(img[y:y+h, x:x+w], size, interpolation=cv2.INTER_AREA)
    m = cv2.moments(patch)
    px, py = [max(0, min(20-d, int(10 - m[key]/max(1, m['m00']))))
              for key, d in zip(('m10', 'm01'), size)]
    out[py:py+size[1], px:px+size[0]] = patch
    return out


def stroke(ch):
    img = np.zeros((100, 100), np.uint8)
    width = random.randint(5, 16)
    if ch in SIGNS:
        paths = SIGNS[ch]
    else:
        paths = [np.random.randint(8, 92, (random.randint(5, 14), 2))]
    jitter = 1.5 if ch == '−' else 4
    for path in paths:
        p = np.rint(path + np.random.normal(0, jitter, (len(path), 2))).astype(np.int32)
        if len(p) == 1:
            cv2.circle(img, tuple(p[0]), random.randint(4, 10), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [p], False, 255, width, cv2.LINE_AA)
    return prepare(img)


def data(folder):
    def load(name, skip):
        with gzip.open(folder / ('emnist-byclass-train-' + name + '.gz')) as f:
            return np.frombuffer(f.read(), np.uint8, offset=skip)
    labels = load('labels-idx1-ubyte', 8)
    images = load('images-idx3-ubyte', 16).reshape(-1, 28, 28).transpose(0, 2, 1)
    assert len(images) == len(labels) == 697932
    fonts = [ImageFont.truetype(str(p), 62) for p in sorted(Path('/usr/share/fonts/truetype').glob('*/*.ttf'))
             if p.name.startswith(('DejaVu', 'Liberation')) and 'Math' not in p.name]
    assert fonts, 'Install DejaVu and Liberation fonts'
    samples, targets = [], []
    for i, ch in enumerate(LABELS+'?'):
        group = []
        if i < 36:
            chosen = np.flatnonzero(labels == i)
            group.extend(prepare(images[j]) for j in np.random.choice(chosen, 4800, replace=len(chosen)<4800))
        if ch in SIGNS or ch == '?':
            group.extend(stroke(ch) for _ in range(1000 if ch == 'X' else 4200))
        for font in fonts:
            for letter in ('#@%&?!*~$' if ch == '?' else ch):
                canvas = Image.new('L', (110, 110))
                ImageDraw.Draw(canvas).text((55, 55), letter, font=font, anchor='mm', fill=255)
                group.extend([prepare(np.asarray(canvas))] * (4 if ch == '?' else 26))
        samples.extend(group)
        targets.extend([i] * len(group))
    return np.stack(samples), np.asarray(targets)


def augment(x):
    n = len(x)
    a = torch.randn(n, 2, 3, device=x.device).clamp(-2, 2)
    a[:, :, :2] *= .105
    a[:, :, 2] *= .052
    a[:, 0, 0] += 1
    a[:, 1, 1] += 1
    grid = F.affine_grid(a, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    # Include thin pen strokes and thick fingertip drawings.
    mix = torch.rand(n, 1, 1, 1, device=x.device) * 1.15 - .47
    return x + mix.relu()*(F.max_pool2d(x, 3, 1, 1) - x) + (-mix).relu()*(-F.max_pool2d(-x, 3, 1, 1) - x)


def export(model):
    arrays = []
    for param in model.parameters():
        values = param.detach().cpu().numpy()
        scale = float(np.abs(values).max()) / 127
        encoded = base64.b64encode(np.rint(values / scale).astype('int8').tobytes()).decode()
        arrays.append([scale, encoded])
    packed = json.dumps(dict(labels=LABELS+'?', arrays=arrays), separators=(',', ':'), ensure_ascii=False)
    page = Path('index.html')
    text = page.read_text()
    text, count = re.subn(r'^    const M0_WEIGHTS = .*;$', '    const M0_WEIGHTS = '+packed+';', text, flags=re.M)
    assert count == 1
    page.write_text(text)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder', type=Path)
    folder = args.parse_args().folder
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, y = data(folder)
    print(len(y), 'examples on', device, flush=True)
    x = torch.from_numpy(x).to(device)[:, None]
    y = torch.from_numpy(y).to(device)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(.18), nn.Linear(800, len(LABELS)+1),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18, eta_min=.0002)
    for epoch in range(18):
        right = 0
        for idx in torch.randperm(len(x), device=device).split(512):
            logits = model(augment(x[idx].float()/255))
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            right += (logits.detach().argmax(1) == y[idx]).sum()
        schedule.step()
        print('epoch', epoch+1, 'augmented train accuracy', float(right)/len(y), flush=True)
    export(model)


if __name__ == '__main__':
    main()
