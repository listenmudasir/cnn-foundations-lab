# CNN Foundations Lab 🎓

**Live demo:** https://listenmudasir.github.io/cnn-foundations-lab/

An interactive, zero-install course on Convolutional Neural Networks — open the page and learn by doing. Built as a single self-contained HTML file.

The landing screen is a **live character recogniser**: scribble a digit, type any character, or drop in any image, and watch it travel through a real CNN — `Image → Conv → ReLU → Pool → Conv → ReLU → Pool → Flatten → Dense → Softmax` — inspecting the genuine tensors at every stage.

The network trains itself in your browser on glyphs the browser rasterises in a dozen fonts, so there is no dataset to download and nothing is pre-recorded. It reaches around 95% on held-out digits (85% across all 26 letters). Uploads are auto-cropped, polarity-corrected and centred the way MNIST does it, and when a picture clearly is not a character the page says so instead of inventing a confident answer.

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

## Goal

After working through all modules and challenges, you should be able to read, reason about, and **design novel CNN architectures** — and re-implement your designs in PyTorch/TensorFlow where every number will match what this lab shows you.
