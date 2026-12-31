**GeoFormer** (BMVC 2024): every building in a satellite image as a **polygon**, written as a sequence of corner coordinates, with a separator token between buildings.

- **Encoder**: SwinV2 (4×4 patches, 4 stages of depth 2, 2, 18, 2) + a feature pyramid (Conv2d → BatchNorm → ReLU → upsample → concat) → **1,296 image tokens** of 512.
- **Decoder**: 8 layers, 24 heads; causal self-attention + cross-attention to the image tokens.
- Loss: next-token cross-entropy. Data: AIcrowd Mapping Challenge, trained from scratch.
- Results: **91.5 AP**, 97.1 boundary AP. Clean vector outlines, but writing them one by one is slow.

Other “GeoFormers” exist (homography, ocean forecasting, point clouds, building heights from Sentinel): this is the satellite-mapping one.

Sources: [paper](https://arxiv.org/abs/2411.16616) · [code](https://github.com/pihalf/GeoFormer)