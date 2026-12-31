**SAM 2** (Meta): click an object once; it is cut out in every frame after. Its trick is **memory**.

- Each frame → **Hiera** encoder → features.
- **Memory attention** (4 blocks): the frame looks at what the object looked like before (the memory bank: prompted frames, recent frames, and short *object pointers*).
- **Mask decoder**: your click (or box, or mask) + those features → the mask, its quality, and whether the object is visible at all.
- **Memory encoder**: the new mask + the frame → a new memory for the next frames.
- Loss: focal + Dice on the mask, plus IoU and visibility; data: SA-1B, SA-V.

**Best now** (Dec 2026): **SAM 3** (DAVIS17 92.2 J&F; also follows a *concept* from text), SAM 2.1-L (90.7), **SAMURAI** for single-object tracking (LaSOT 74.2 AUC), FC-Track for many objects (MOT17 HOTA 67.0).

Sources: [SAM 2](https://arxiv.org/abs/2408.00714) · [SAM 3](https://arxiv.org/abs/2511.16719) · [SAMURAI](https://arxiv.org/abs/2411.11922) · [FC-Track](https://arxiv.org/abs/2603.12758)