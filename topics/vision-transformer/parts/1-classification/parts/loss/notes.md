The loss: −log(probability given to the right answer). Backprop starts here.

- **Here:** target 285 · (B, 1000) → scalar
- **Between:** Classifier head → *Loss* → end
- **Code:** `loss = F.cross_entropy(logits, labels, ignore_index=-100)`
- **Watch:** Labels set to −100 (image tokens, the prompt) don’t count.
