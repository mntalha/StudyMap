What its code does, step by step:

1. a coordinate is one of 512 steps: a “word”; two more words: the class “road”, and “end”
2. your click, then the road's vertices
3. (1, T): road, x1, y1, x2, y2, …, end

- **Here:** (B, 10)
- **Between:** start → *Map → tokens* → Token embedding, Next-token loss
- **Code:** `tokens = torch.tensor([ids])`
