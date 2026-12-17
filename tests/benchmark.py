"""Measure top-1 accuracy through the actual browser preprocessing and JS inference."""
import argparse
import base64
import gzip
import shutil
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright


def measure(page, folder, count):
    def load(name, skip):
        with gzip.open(folder / ('emnist-byclass-test-' + name + '.gz')) as f:
            return np.frombuffer(f.read(), np.uint8, offset=skip)
    labels = load('labels-idx1-ubyte', 8)
    pixels = load('images-idx3-ubyte', 16).reshape(-1, 28, 28).transpose(0, 2, 1)
    assert len(pixels) == len(labels) == 116323
    sets = [('digits', range(10)), ('letters', range(10, 36))]
    if page.locator('[data-m0-set="auto"]').count():
        sets.append(('auto', range(36)))
    for key, classes in sets:
        page.locator('[data-m0-set="'+key+'"]').click()
        page.wait_for_function('key => LAB.m0.setKey===key && LAB.m0.ready && !LAB.m0.training && !LAB.m0.building', arg=key, timeout=120000)
        correct = n = 0
        for y in classes:
            selected = pixels[np.flatnonzero(labels == y)[:count or None]]
            n += len(selected)
            encoded = base64.b64encode(selected.tobytes()).decode('ascii')
            pred = page.evaluate('''b64 => {
              const s = LAB.m0, data = atob(b64), out = [];
              const cv = document.createElement('canvas');
              cv.width = cv.height = 28;
              const ctx = cv.getContext('2d'), img = ctx.createImageData(28,28);
              for (let j=0; j<data.length; j+=784) {
                for (let i=0;i<784;i++) {
                  const v = data.charCodeAt(j+i);
                  img.data.set([v,v,v,255], i*4);
                }
                ctx.putImageData(img,0,0);
                const x = m0PrepareFromCanvas(cv).gray;
                const p = m0Fwd(s.net, x, s.ws).probs;
                out.push(p.indexOf(Math.max(...p)));
              }
              return out;
            }''', encoded)
            correct += pred.count(y-classes.start)

        print(f'{key}: {correct}/{n} ({correct/n:.2%})', flush=True)


def browser(p):
    chrome = shutil.which('google-chrome') or shutil.which('chromium')
    return p.chromium.launch(executable_path=chrome, headless=True, chromium_sandbox=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--count', type=int, default=100, help='First N images per class, 0 for all')
    parser.add_argument('--page', type=Path, default=Path('index.html'))
    args = parser.parse_args()
    with sync_playwright() as p:
        b = browser(p)
        page = b.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror', lambda e: print('JS error:', e, flush=True))
        page.add_init_script('let testSeed=2026; Math.random=()=>((testSeed=(Math.imul(1664525,testSeed)+1013904223)>>>0)/4294967296)')
        page.goto(args.page.resolve().as_uri(), timeout=90000)
        measure(page, args.folder, args.count)
        b.close()


if __name__ == '__main__':
    main()
