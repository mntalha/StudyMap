**Tokenizer**

GPT-2 cuts text into **BPE** pieces: frequent pairs of characters are merged, again and again, into 50,257 pieces. A space belongs to the word after it (“ cat”).

The tiny model in *transformer-step-by-step* has only **10 tokens**, so every number can be followed by hand.

**From my earlier notes**

The embedding of token $i$ is row $i$ of $W_E \in \mathbb{R}^{V \times d}$ (GPT-2: $V = 50257$, $d = 768$).

```python
ids = tokenizer.encode("the cat says meow")
```

Example: "the cat" → ["the", " cat"] → ids [464, 3797].
