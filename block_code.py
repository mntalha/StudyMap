"""What each block does, as PyTorch code. StudyMap runs it on a real sample and shows the value after every line.

Each function is one kind of block. It takes the block's inputs (x, or several), and any of these by name:
  p       the block's settings from the board, like p['heads']
  w       its weights, like w['W']: trained ones (GPT-2, ViT) or small random ones
  sample  what you run: sample.text, sample.image, sample.ids (the token ids), sample.is_text
You can change a block's code on the board (Look Inside › Edit Code); this file keeps the originals.
Numbered comments (# 1. normalize each token) split a block into the steps Step by Step shows.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


# ---------- inputs ----------

def tokens(sample):
    ids = sample.tokenizer.encode(sample.text)      # words → token ids (GPT-2's tokenizer)
    x = torch.tensor([ids])                         # a batch of one sentence: (1, T)
    return x


def image(sample, p):
    picture = sample.image.convert('L' if p['channels'] == 1 else 'RGB').resize((p['width'], p['height']))
    x = torch.tensor(np.array(picture), dtype=torch.float32)      # pixels, each 0…255: (H, W, 3)
    x = x.reshape(p['height'], p['width'], -1).permute(2, 0, 1)    # colors first: (3, H, W)
    x = (x / 255 - 0.5) / 0.5                                      # centered: -1…1
    return x[None]                                                 # a batch of one image: (1, 3, H, W)


def tensor(p):
    x = torch.randn(p['sizes'])     # made-up numbers in the shape you set (B → 1, other letters → 8)
    return x


# ---------- embeddings ----------

def embedding(x, w):
    out = w['table'][x]             # each token id picks its row of the table: (B, T) → (B, T, dim)
    return out


def patch_embed(x, p, w):
    s = p['patch']                                          # each patch is s×s pixels (16×16)
    patches = F.conv2d(x, w['W'], w['b'], stride=s)         # one vector per patch: (B, dim, H/s, W/s)
    out = patches.flatten(2).transpose(1, 2)                # the patches in a row: (B, N, dim)
    return out


def cls_token(x, w):
    cls = w['cls'].expand(x.shape[0], -1, -1)       # one learned vector, for each image: (B, 1, dim)
    out = torch.cat([cls, x], dim=1)                # put it in front of the patches: (B, N+1, dim)
    return out


def positional(x, p, w):
    T, d = x.shape[1], x.shape[2]
    if p['type'] == 'learned':                      # GPT-2 and ViT learn one vector per position
        pe = w['table'][:T]
    else:                                           # the original Transformer: waves of different speeds
        pos = torch.arange(T)[:, None]              # 0, 1, 2, … one row per position
        i = torch.arange(0, d, 2)                   # 0, 2, 4, … every other feature
        angle = pos / 10000 ** (i / d)              # fast waves on the left, slow ones on the right
        pe = torch.zeros(T, d)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
    out = x + pe                                    # now each token also says where it is
    return out


# ---------- attention and transformers ----------

def mha(x, p, w, sample):
    B, T, d = x.shape
    h = p['heads']                                              # h heads, each looks at d/h features
    q, k, v = (x @ w['qkv'] + w['qkv_b']).split(d, dim=-1)      # 1. queries, keys and values
    q = q.view(B, T, h, d // h).transpose(1, 2)                 #    split into heads: (B, h, T, d/h)
    k = k.view(B, T, h, d // h).transpose(1, 2)
    v = v.view(B, T, h, d // h).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d // h)        # 2. how well each token matches every other
    if sample.is_text:                                          #    text: a word can't look at later words
        scores = scores.masked_fill(torch.ones(T, T).triu(1).bool(), float('-inf'))
    att = scores.softmax(dim=-1)                                # 3. where each token looks (rows sum to 1)
    y = (att @ v).transpose(1, 2).reshape(B, T, d)              # 4. mix the values, join the heads
    out = y @ w['proj'] + w['proj_b']                           # 5. one more linear layer
    return out


def transformer(x, p, w, sample):
    # One block. It runs p['repeat'] times (12 in GPT-2 and ViT), each time with that layer's own weights w.
    B, T, d = x.shape
    h = p['heads']
    a = F.layer_norm(x, (d,), w['ln1_g'], w['ln1_b'])           # 1. normalize each token
    q, k, v = (a @ w['qkv'] + w['qkv_b']).split(d, dim=-1)      # 2. queries, keys and values
    q = q.view(B, T, h, d // h).transpose(1, 2)                 #    split into h heads: (B, h, T, d/h)
    k = k.view(B, T, h, d // h).transpose(1, 2)
    v = v.view(B, T, h, d // h).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d // h)        # 3. how well each token matches every other
    if sample.is_text:                                          #    text: no looking at later words
        scores = scores.masked_fill(torch.ones(T, T).triu(1).bool(), float('-inf'))
    att = scores.softmax(dim=-1)                                # 4. where each token looks (rows sum to 1)
    y = (att @ v).transpose(1, 2).reshape(B, T, d)              # 5. mix the values, join the heads
    x = x + y @ w['proj'] + w['proj_b']                         # 6. add it to the input (residual)
    m = F.layer_norm(x, (d,), w['ln2_g'], w['ln2_b'])           # 7. normalize again
    m = F.gelu(m @ w['fc'] + w['fc_b'])                         # 8. feed-forward: widen, GELU
    x = x + m @ w['out'] + w['out_b']                           # 9. narrow back and add (residual)
    return x


# ---------- MLP and normalization ----------

def linear(x, w):
    out = x @ w['W'] + w['b']       # y = xW + b
    return out


def ffn(x, w):
    hidden = F.gelu(x @ w['W1'] + w['b1'])      # widen: dim → hidden, then GELU
    out = hidden @ w['W2'] + w['b2']            # and back to dim
    return out


def layernorm(x, w):
    mean = x.mean(-1, keepdim=True)                     # each token's average feature
    var = x.var(-1, keepdim=True, unbiased=False)       # and how spread out its features are
    xhat = (x - mean) / torch.sqrt(var + 1e-5)          # now: average 0, spread 1
    out = xhat * w['g'] + w['b']                        # a learned scale and shift
    return out


def batchnorm(x, w):
    mean = x.mean(dim=(0, 2, 3), keepdim=True)                  # each channel's average, over the whole image
    var = x.var(dim=(0, 2, 3), keepdim=True, unbiased=False)
    out = (x - mean) / torch.sqrt(var + 1e-5) * w['g'] + w['b']
    return out


# ---------- activations ----------

def relu(x):
    out = torch.clamp(x, min=0)                         # negatives become 0
    return out


def gelu(x):
    out = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))   # like ReLU, but smooth around 0
    return out


def softmax(x, p):
    e = torch.exp(x - x.max(dim=p['dim'], keepdim=True).values)    # minus the largest, so exp can't overflow
    out = e / e.sum(dim=p['dim'], keepdim=True)                     # each row now sums to 1
    return out


# ---------- operations ----------

def dropout(x, p):
    keep = torch.rand(x.shape) >= p['p']        # while training: keep each value with chance 1 - p
    out = x                                     # when the model is used (like now), nothing is dropped
    return out


def identity(x):
    return x


def add(*xs):
    out = sum(xs)                   # a residual: the input plus what the layers added
    return out


def concat(*xs, p):
    out = torch.cat(xs, dim=p['dim'])
    return out


def mean_tokens(x):
    out = x.mean(dim=1)             # average all tokens: (B, N, dim) → (B, dim)
    return out


def take_cls(x):
    out = x[:, 0]                   # keep only the first token, the CLS token: (B, dim)
    return out


def flatten(x):
    out = x.flatten(1)              # (B, C, H, W) → (B, C·H·W)
    return out


# ---------- convolution ----------

def conv2d(x, p, w):
    out = F.conv2d(x, w['W'], w['b'], stride=p['stride'], padding=p['padding'])    # slide each filter over the image
    return out


def maxpool(x, p):
    out = F.max_pool2d(x, p['kernel'], p['stride'])     # keep the largest value in each window
    return out


def global_pool(x):
    out = x.mean(dim=(2, 3))        # each channel → its average: (B, C)
    return out


# ---------- heads and losses ----------

def lm_head(x, w):
    logits = x @ w['W']             # a score for every word in the vocabulary: (B, T, vocab)
    return logits


def classifier(x, w):
    logits = x @ w['W'] + w['b']    # a score for each class: (B, classes)
    return logits


def cross_entropy(x, sample):
    if sample.ids is None:
        raise ValueError('needs the right answers: a text sample has them (each next word)')
    scores = x[0, :-1]                                          # the scores at each position…
    target = sample.ids[0, 1:]                                  # …for the word that really comes next
    chance = scores.softmax(-1)[torch.arange(len(target)), target]      # the chance given to the right word
    loss = -torch.log(chance).mean()                            # small when those chances are high
    return loss


def output(x):
    return x


def custom(x):
    out = x                         # write what this layer does
    return out
