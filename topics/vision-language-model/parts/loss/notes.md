**Masked loss: which positions count**

```
tokens : <bos> <image>×16  where is the cup <sep>  pick red cup <eos>
labels :  -100  -100 ×16   -100 -100 ...  -100   pick red cup <eos>
```

- `-100` means *no answer here*: `F.cross_entropy(…, ignore_index=-100)` skips it.
- So the gradient starts only from the answer tokens; the image tokens still get gradients, because the answer **looked at** them.
- From *edge-vlm-robot*: `tokenizer.py` (lines 53–61) and `model.py` (lines 288–294).