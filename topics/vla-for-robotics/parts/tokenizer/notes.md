Cuts the text into tokens (word pieces) and gives each its number in the vocabulary.

- **Here:** text → (B, T)
- **Between:** Instruction → *Tokenizer* → Token embedding
- **Code:** `ids = tokenizer(text)  # "a cat" → [64, 3797]`
- **Watch:** One word can be 1 token or 3. GPT-2’s vocabulary has 50,257 pieces.
