**Generation**

1. **Prefill**: run the whole prompt once.
2. **Decode**: add one token at a time; only the new token is computed.
3. **KV cache**: the keys and values of earlier tokens are kept, not made again.