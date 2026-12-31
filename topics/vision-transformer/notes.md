**Images, the Transformer way**

Go in order: **1 · Classification**, then **2 · Object detection**, then **3 · Segmentation**. Each opens a board you can run.

- An image is cut into **patches**; each patch becomes a token.
- Unlike text, every patch may look at every other (no mask).
- The tiny model of *vision-transformer-step-by-step*: 8×8 pictures, 16 patches of 2×2, width 12, 2 heads, 2 blocks.