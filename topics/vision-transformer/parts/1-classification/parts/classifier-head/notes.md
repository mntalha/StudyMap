Scores each class from one vector per sample.

- **Here:** 1,000 classes · (B, 768) → (B, 1000)
- **Between:** Take CLS token → *Classifier head* → Loss
- **Code:** `logits = x @ W.T + b`
