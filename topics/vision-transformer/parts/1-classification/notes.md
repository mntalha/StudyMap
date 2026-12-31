**Classification** (ViT-Base, trained on ImageNet)

1. **224×224 image → 196 patches** of 16×16, each one a 768-number vector.
2. A learned **[CLS]** token goes in front; **positions** are added.
3. **12 Transformer blocks**: every token looks at every other.
4. **[CLS]** now sums up the image: the head scores 1,000 classes.
5. **Loss**: −log(chance of the right class). Target 285 is “Egyptian cat”; change it on the Loss block. **Backward** shows how each patch changes the loss.