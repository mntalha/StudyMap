What its code does, step by step:

1. the keypoint map: likely vertices
2. non-maximum suppression: local peaks…; …likely enough to be a vertex

- **Here:** (B, 3, 16, 16) → (B, 1, 16, 16)
- **Between:** Probabilities → *Vertices (NMS)* → end
- **Code:** `vertices = (peaks & (keypoint > 0.5)).float()`
