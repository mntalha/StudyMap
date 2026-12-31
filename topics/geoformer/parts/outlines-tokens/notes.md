What its code does, step by step:

1. a coordinate is one of 224 pixel positions; two more words: “next building”, “end”
2. two buildings, each an outline of corners
3. x, y of each corner, then “next building”

- **Here:** (B, 18)
- **Between:** start → *Outlines → tokens* → Token embedding, Next-token loss
- **Code:** `tokens = torch.tensor([ids])`
