**Segmentation**

Every **patch row** predicts the class of each of its pixels: 4 pixels × 4 classes per patch in the tiny model. The loss is averaged over all 64 pixels.