**Vision-language model** (like *edge-vlm-robot*’s TinyVLM, small random weights)

1. **Image 64×64 → 16 patches → vision encoder**: 16 image tokens of 128 numbers.
2. **Projector**: 128 → 192, the language model’s width. Now an image token looks like a word.
3. **Join**: the 16 image tokens go *in front of* the text tokens: one sequence.
4. **Language model** (masked): predicts each next token.
5. **Loss**: image tokens have **no answer**: their label is **−100**, so they are **left out of the loss**. Open **Loss** in Step by Step to see the grey chips.