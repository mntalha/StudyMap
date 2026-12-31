**Finding ships, planes and cars from space**, with **rotated** boxes (x, y, w, h, angle): seen from above, objects lie at any angle.

**Strip R-CNN** (2025) — one of the best on DOTA:
- **StripNet** backbone: long thin filters (**1×19 and 19×1**) see elongated objects with few weights.
- Feature pyramid (small objects) → **oriented proposals** → rotated RoIAlign (each 256×7×7) → heads for class, angle and position. The board runs a simpler one-stage version: a class and a rotated box per grid cell.
- Loss: cross-entropy for the class, Smooth-L1 for the box.

**Scores** (DOTA-v1.0 mAP): Strip R-CNN-S **82.28** (82.75 with an ensemble), LSKNet-S **81.64**; DOTA-v1.5: 72.27; DIOR-R: 68.70. Datasets: DOTA, DIOR-R, FAIR1M, xView.

Sources: [Strip R-CNN](https://arxiv.org/abs/2501.03775) · [code](https://github.com/HVision-NKU/Strip-R-CNN)