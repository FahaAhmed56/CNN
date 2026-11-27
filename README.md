# 👁️ CNN Vision Lab: Convolutional Neural Network from Scratch

A tiny **convolutional neural network (CNN)** written from scratch in NumPy (with hand-written backpropagation, gradient-checked), compared head-to-head with a plain neural network (MLP) of the same size on handwritten digits.
The question: **does a CNN really handle shifted images better?** The answer turned out to be more interesting than "yes".

![CNN Vision Lab](screenshots/app.png)
*The screenshot shows a hand-picked example where the CNN is right and the MLP is wrong after a 1-pixel shift. The fair, averaged comparison is in the table below.*

## Results
Both networks: about 1,400 parameters, same 1,437 training digits, tested on 360 unseen digits shifted 0, 1 or 2 pixels in every direction.

| Model | Parameters | Unshifted | Shifted 1 px | Shifted 2 px |
|---|---|---|---|---|
| CNN, normal training | 1,370 | 97.8% | 40.8% | 11.3% |
| MLP, normal training | 1,510 | 97.8% | 34.1% | 10.7% |
| **CNN, trained on shifted digits** | 1,370 | **95.3%** | **93.8%** | **33.6%** |
| MLP, trained on shifted digits | 1,510 | 88.6% | 87.9% | 22.7% |

![Shift robustness](screenshots/shift_robustness.png)

### What this shows
1. **A CNN is *not* automatically shift-proof.** With normal training, a 1-pixel shift breaks it almost as badly as the MLP (40.8% vs 34.1%). Convolution is *equivariant* (when the digit moves, the filter responses move with it), not *invariant*. The final layer still reads those responses at fixed positions.
2. **The CNN's real advantage is efficiency.** When trained on shifted digits (*data augmentation*), the CNN reaches **93.8%** on shifted test digits with *fewer* parameters, while the MLP manages 87.9%. The CNN reuses each 3×3 filter at all 64 positions (*weight sharing*), so learning "a stroke here" also teaches "a stroke there". The MLP has to learn every position separately.
3. **Neither generalises beyond what it saw.** Both were trained with shifts of at most 1 pixel, and both fail at 2.

![Training curves](screenshots/training.png)

![Learned filters](screenshots/filters.png)

The 8 filters the CNN learned by itself (top) and where each one fires on a "3" (bottom). Some respond to horizontal strokes, others to diagonal edges.

## The app
Open `web/index.html` in your browser.
- **Paint** a digit on the 8×8 grid, or **load a real one** from the test set
- **Shift it** with the arrow buttons and watch both networks' predictions change
- **What the CNN sees:** its 8 learned filters and their live feature maps for your digit

## How it works
```
CNN:  8×8 image → convolution: 8 filters of 3×3 (same padding) → ReLU → 2×2 max-pool → 4×4×8 = 128 → dense → 10 digits
MLP:  8×8 image → flatten to 64 → dense 20 → ReLU → dense → 10 digits
```
- **Convolution:** slide each 3×3 filter over the image. At every pixel, multiply the 3×3 neighbourhood by the filter and sum. Implemented with **im2col**: gather all 3×3 patches into a matrix, so the whole convolution becomes one matrix multiply.
- **Max-pool:** keep the strongest response in each 2×2 block. Its backward pass sends the gradient only to the winning pixel.
- **Backpropagation** is hand-written for every layer and verified against numerical gradients (`training/gradcheck.py`, max relative error about 2 × 10⁻⁹).
- **Training:** Adam optimiser, 40 epochs, batches of 32. Augmentation shifts each image by a random −1…+1 pixels every time it's seen.

## Run it yourself
```bash
pip install -r requirements.txt
python training/gradcheck.py   # verify backprop
python training/train.py       # ~5 s: trains all 4 models, shift test, charts, exports web/model.js
node web/test.js               # 4 tests incl. JS = Python outputs
```

## Files
```
training/
  nets.py         # CNN + MLP + Adam from scratch
  gradcheck.py    # numerical gradient check
  train.py        # 4 training runs, shift robustness test, charts, export
  results.json
web/
  index.html, style.css, app.js   # paint grid, shift pad, predictions, filters + feature maps
  nets.js         # forward passes in JavaScript
  model.js        # trained weights + sample digits (generated)
  test.js
screenshots/
```

## License
MIT
