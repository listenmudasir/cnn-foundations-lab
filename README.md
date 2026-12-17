# CNN Foundations Lab

[Open the interactive lab](https://listenmudasir.github.io/cnn-foundations-lab/) · [Training code](tools/train.py) · [Browser tests](tests/browser.py)

Draw a character, type one, or upload a cropped image. Follow its pixels through two convolution blocks and inspect the actual activations, learned filters, logits and softmax scores. Inference runs locally. The model is embedded in `index.html`, so the first prediction requires no training or separate model download. The page uses external styles, fonts and Three.js.

## Three experiments to try

1. **Change the answer set.** Draw a loop in Auto. Switch between digits and uppercase letters. The input and feature maps stay fixed. Only the rows of the final classifier and the softmax denominator change.
2. **Change a stroke.** Select Math and draw a minus sign. Add a vertical line to make a plus. Open *Why did one score win?* and undo the stroke. Compare the top two scores.
3. **Change the training data.** In digits or letters, draw a character and record the prediction. Open *Train a second CNN on fonts*. Test the same drawing after training, then restore the handwriting model. The experiment reports accuracy on new printed samples. It also changes initialization and optimization, so it is an illustration of distribution shift, not a controlled estimate of its size.

## What the model can read

- **Auto** considers digits, A–Z, the math signs below and a rejection class shown as `?`. Multiplication and X share a class. The display flags possible interpretations such as 0/O and 1/I without changing the raw ranking.
- **0–9** and **A–Z** restrict the classifier to the selected set. **Math** supports `+ − × ÷ = < >`. Use one character per image. Typed lowercase letters are capitalized. Typing chooses a set automatically, then drawing restores the last manually selected set.
- **Limits.** Avoid sentences, busy backgrounds and unsupported symbols. Auto learned some scribbles and punctuation as negatives. It cannot reject everything unfamiliar. A high softmax score only describes competition among the enabled classes. The interface flags low scores and close calls, and rejects extreme ink coverage.

## Handwriting benchmark

The test loads images from the official EMNIST ByClass **test** split into Chrome canvases. Both versions use their own browser preprocessing and forward pass. The score counts the highest raw model score, including mistakes on similar shapes, before any display hints or warnings. All available examples of digits and uppercase letters are included.

| Answer set | Test images | Original font-only demo | Embedded model |
| --- | ---: | ---: | ---: |
| Digits | 57,918 | 51.22% | **99.03%** |
| Uppercase letters | 31,346 | 55.49% | **97.00%** |
| Auto on digits and uppercase letters | 89,264 | Unavailable | **87.42%** |

The restricted modes supply the character family in advance. Auto must distinguish visually similar shapes like 0 and O. The original scores are from one seeded browser run of [ac3ab15](https://github.com/listenmudasir/cnn-foundations-lab/commit/ac3ab15) and may vary with fonts and browser. The benchmark does not estimate accuracy on math signs, photos or every drawing style.

[Browser regression tests](tests/browser.py) replay 22 stroke patterns, including all seven math signs. They also test 43 typed characters, light and dark backgrounds, transparency, undo, model restoration, narrow screens and module navigation. These are functional checks, separate from the handwriting benchmark.

## Model and data

The embedded model uses a 20 × 20 grayscale input. Two 3 × 3 convolutions with 16 and 32 channels each use ReLU and 2 × 2 max pooling. The resulting 800 features feed a linear classifier. Auto uses 43 outputs and 39,243 parameters. The browser decodes six signed 8-bit weight and bias arrays and computes with floating-point values.

Training combines handwritten digits and capitals from [EMNIST ByClass](https://www.nist.gov/itl/products-and-services/emnist-dataset), printed examples, generated math strokes and negative examples. Augmentation varies position, slant, scale and stroke thickness. See Cohen et al., [EMNIST](https://arxiv.org/abs/1702.05373). No handwriting dataset is bundled with the page.

### Reproduce the tests

Use a Python environment with NumPy, Pillow and Playwright, plus Chrome or Chromium. If needed, install the browser with `python -m playwright install chromium`. Extract the [NIST gzip archive](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip) and point the benchmark at the directory containing the compressed `emnist-byclass-test-*` files.

```sh
python tests/browser.py
python tests/benchmark.py /path/to/gzip --count 0
```

The benchmark defaults to the first 100 examples per class. Set `--count 0` for the full test. To compare with the previous implementation, run `git show ac3ab15:index.html > /tmp/cnn-original.html` and add `--page /tmp/cnn-original.html` to the benchmark command.

To retrain, also install PyTorch, OpenCV and the DejaVu and Liberation fonts on Linux. Run `python tools/train.py /path/to/gzip` from the repo root. This rewrites the embedded weights using only training data. Available fonts, library versions and hardware can affect results.

## The course modules

| # | Module | What you learn |
|---|--------|----------------|
| 1 | Kernel Convolution | Sliding-window dot products, hand-designed edge detectors (Sobel, Laplacian) |
| 2 | Stride & Padding | Output-size formula, valid vs same padding, downsampling |
| 3 | Activations | ReLU / Leaky / GELU / Sigmoid, dead neurons, gradient health |
| 4 | Pooling & Invariance | Max vs average pooling, translation-invariance experiment |
| 5 | 3D Receptive Field | Interactive Three.js stack — why deep 3×3 beats one big kernel |
| 6 | Backpropagation | Live computational graph, chain rule with your numbers, gradient-descent playground |
| 7 | Training Lab | A real 151-parameter CNN trains live in your browser — watch kernels self-organize |
| 8 | Architecture Studio | Design your own CNN: shapes, params, receptive field, LeNet/VGG presets, Design Coach |
| 9 | 📷 Image Lab | Upload **your own photo** (or webcam) — trace any activation back to the exact pixels it saw, in 2D and 3D |

Plus **10 auto-verified lab challenges** with progress saved in your browser (🎓 button, top right).
