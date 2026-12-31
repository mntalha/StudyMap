"""A small, inspectable transformer. Arrays hold one sequence, one row per token.

Inference: `forward(ids)` runs a whole sequence; `forward(new_ids, cache)` runs only new tokens and reuses the
keys and values stored in a KV cache. Training: `backward` computes the gradient of the next-token loss for every
weight by backpropagation, and `train` repeats forward → loss → backward → update.
"""

from dataclasses import dataclass

import numpy as np


VOCAB = ("the", "cat", "dog", "duck", "says", "meow", "woof", "quack", "<bos>", "<eos>")
TOKEN_TO_ID = {word: i for i, word in enumerate(VOCAB)}
EXAMPLES = ("the cat says meow <eos>", "the dog says woof <eos>", "the duck says quack <eos>")


def encode(text: str) -> np.ndarray:
    words = text.lower().split()
    if not words:
        raise ValueError("Enter at least one word.")
    for word in words:
        if word not in TOKEN_TO_ID:
            raise ValueError(f"Unknown token {word!r}. Choose from: {', '.join(VOCAB)}")
    return np.array([TOKEN_TO_ID[word] for word in words])


def decode(ids: np.ndarray) -> str:
    return " ".join(VOCAB[i] for i in ids)


def softmax(x: np.ndarray) -> np.ndarray:
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def layer_norm(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)


def causal_mask(n_queries: int, n_keys: int | None = None) -> np.ndarray:
    """True means the query (row) may read the key (column), including itself.

    The queries are the last n_queries of the n_keys tokens, so with a KV cache every new token may read all the
    cached tokens before it.
    """
    n_keys = n_queries if n_keys is None else n_keys
    return np.tri(n_queries, n_keys, n_keys - n_queries, dtype=bool)


@dataclass
class HeadTrace:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    scores: np.ndarray
    masked_scores: np.ndarray
    weights: np.ndarray
    context: np.ndarray


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, allowed: np.ndarray | None = None
) -> HeadTrace:
    scores = (q @ k.T) / np.sqrt(q.shape[-1])
    masked_scores = scores
    if allowed is not None:
        if allowed.shape != scores.shape or allowed.dtype != np.bool_:
            raise ValueError("Use a boolean mask with one row per query and one column per key.")
        if not allowed.any(axis=1).all():
            raise ValueError("Each query needs at least one visible key.")
        masked_scores = np.where(allowed, scores, -np.inf)
    weights = softmax(masked_scores)
    context = weights @ v
    return HeadTrace(q, k, v, scores, masked_scores, weights, context)


@dataclass
class AttentionTrace:
    heads: list[HeadTrace]
    joined: np.ndarray
    output: np.ndarray


@dataclass
class LayerCache:
    """The keys and values one block's heads made for every token so far: keys[h] is (tokens, d_head)."""

    keys: list[np.ndarray]
    values: list[np.ndarray]


@dataclass
class KVCache:
    """One LayerCache per block. Queries are not kept: a token's query is only used for that token's own row."""

    layers: list[LayerCache]

    @property
    def length(self) -> int:
        """How many tokens are stored; the next token goes to this position."""
        return len(self.layers[0].keys[0])


class MultiHeadAttention:
    def __init__(self, width: int, n_heads: int, rng: np.random.Generator) -> None:
        if width < 1 or n_heads < 1 or width % n_heads:
            raise ValueError("Choose a positive width divisible by the number of heads.")
        shape = (n_heads, width, width // n_heads)
        scale = 1 / np.sqrt(width)
        self.w_q = rng.normal(0, scale, shape)
        self.w_k = rng.normal(0, scale, shape)
        self.w_v = rng.normal(0, scale, shape)
        self.w_o = rng.normal(0, scale, (width, width))

    def forward(
        self, query_states: np.ndarray, memory: np.ndarray, allowed: np.ndarray | None = None,
        cache: LayerCache | None = None,
    ) -> AttentionTrace:
        heads = []
        for h in range(len(self.w_q)):
            q = query_states @ self.w_q[h]
            k = memory @ self.w_k[h]
            v = memory @ self.w_v[h]
            if cache is not None:
                cache.keys[h] = np.concatenate([cache.keys[h], k])      # the new rows go below the stored ones
                cache.values[h] = np.concatenate([cache.values[h], v])
                k, v = cache.keys[h], cache.values[h]                   # attend over every stored row
            heads.append(scaled_dot_product_attention(q, k, v, allowed))
        joined = np.concatenate([head.context for head in heads], axis=-1)
        output = joined @ self.w_o
        return AttentionTrace(heads, joined, output)


@dataclass
class BlockTrace:
    normalized: np.ndarray
    attention: AttentionTrace
    after_attention: np.ndarray
    ff_input: np.ndarray
    ff_hidden: np.ndarray
    ff_output: np.ndarray
    output: np.ndarray


class TransformerBlock:
    def __init__(self, width: int, n_heads: int, ff_width: int, rng: np.random.Generator) -> None:
        self.attention = MultiHeadAttention(width, n_heads, rng)
        self.w_in = rng.normal(0, 1 / np.sqrt(width), (width, ff_width))
        self.w_out = rng.normal(0, 1 / np.sqrt(ff_width), (ff_width, width))

    def feed_forward(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0, normalized @ self.w_in)
        return hidden, hidden @ self.w_out

    def forward(self, x: np.ndarray, allowed: np.ndarray | None = None,
                cache: LayerCache | None = None) -> BlockTrace:
        normalized = layer_norm(x)
        attention = self.attention.forward(normalized, normalized, allowed, cache)
        after_attention = x + attention.output
        ff_input = layer_norm(after_attention)
        ff_hidden, ff_output = self.feed_forward(ff_input)
        output = after_attention + ff_output
        return BlockTrace(normalized, attention, after_attention, ff_input, ff_hidden, ff_output, output)


@dataclass
class ForwardTrace:
    ids: np.ndarray
    token_vectors: np.ndarray
    position_vectors: np.ndarray
    embeddings: np.ndarray
    allowed: np.ndarray
    blocks: list[BlockTrace]
    hidden: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray


class TinyTransformer:
    """A pre-norm, decoder-only language model; forward keeps intermediates for inspection."""

    def __init__(
        self, *, width: int = 8, n_heads: int = 2, ff_width: int = 16,
        n_layers: int = 2, max_length: int = 16, seed: int = 7
    ) -> None:
        if min(width, n_heads, ff_width, n_layers, max_length) < 1:
            raise ValueError("All model dimensions must be positive.")
        rng = np.random.default_rng(seed)
        self.token_embeddings = rng.normal(0, 0.7, (len(VOCAB), width))
        self.position_embeddings = rng.normal(0, 0.2, (max_length, width))
        self.blocks = [TransformerBlock(width, n_heads, ff_width, rng) for _ in range(n_layers)]
        self.w_vocab = rng.normal(0, 1 / np.sqrt(width), (width, len(VOCAB)))

    def parameters(self) -> dict[str, np.ndarray]:
        """Every learned table, by name. Training updates these arrays in place."""
        params = {"token_embeddings": self.token_embeddings, "position_embeddings": self.position_embeddings}
        for b, block in enumerate(self.blocks, start=1):
            attention = block.attention
            params |= {f"block{b}.w_q": attention.w_q, f"block{b}.w_k": attention.w_k,
                       f"block{b}.w_v": attention.w_v, f"block{b}.w_o": attention.w_o,
                       f"block{b}.w_in": block.w_in, f"block{b}.w_out": block.w_out}
        params["w_vocab"] = self.w_vocab
        return params

    def new_cache(self) -> KVCache:
        """An empty KV cache for this model."""
        n_heads, _, d_head = self.blocks[0].attention.w_k.shape

        def empty() -> list[np.ndarray]:
            return [np.zeros((0, d_head)) for _ in range(n_heads)]

        return KVCache([LayerCache(empty(), empty()) for _ in self.blocks])

    def embed(self, ids: np.ndarray, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Token vectors, and the position vectors of positions start, start + 1, ..."""
        ids = np.asarray(ids)
        max_length = len(self.position_embeddings)
        if ids.ndim != 1 or ids.size < 1 or start + ids.size > max_length:
            raise ValueError(f"Supply one sequence of token IDs; the model has {max_length} positions in all.")
        if not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= len(VOCAB)).any():
            raise ValueError(f"Token IDs must be integers from 0 to {len(VOCAB) - 1}.")
        return self.token_embeddings[ids], self.position_embeddings[start:start + len(ids)]

    def forward(self, ids: np.ndarray, cache: KVCache | None = None) -> ForwardTrace:
        """Run tokens through the model.

        With a KV cache, `ids` are only the new tokens: they continue at position cache.length, read the cached keys
        and values, and add their own to the cache. Their results equal running every token again without a cache.
        """
        if cache is not None and len(cache.layers) != len(self.blocks):
            raise ValueError("This cache belongs to a model with a different number of blocks.")
        start = 0 if cache is None else cache.length
        ids = np.asarray(ids)
        token_vectors, position_vectors = self.embed(ids, start)
        embeddings = token_vectors + position_vectors
        allowed = causal_mask(len(embeddings), start + len(embeddings))
        x = embeddings
        blocks = []
        for b, block in enumerate(self.blocks):
            result = block.forward(x, allowed, None if cache is None else cache.layers[b])
            blocks.append(result)
            x = result.output
        hidden = layer_norm(x)
        logits = hidden @ self.w_vocab
        probabilities = softmax(logits)
        return ForwardTrace(ids, token_vectors, position_vectors, embeddings, allowed, blocks,
                            hidden, logits, probabilities)


def next_token_loss(trace: ForwardTrace, targets: np.ndarray) -> np.ndarray:
    """Cross-entropy of every row: −log(the probability it gave to the right next token)."""
    return -np.log(trace.probabilities[np.arange(len(targets)), targets])


def layer_norm_backward(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """The gradient at the input of layer_norm(x), given the gradient at its output; row by row."""
    sigma = np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    x_hat = (x - x.mean(axis=-1, keepdims=True)) / sigma
    return (grad - grad.mean(axis=-1, keepdims=True) - x_hat * (grad * x_hat).mean(axis=-1, keepdims=True)) / sigma


@dataclass
class BackwardTrace:
    """Gradients of the loss: at the scores, at the rows between the layers, and for every weight."""

    logits: np.ndarray
    hidden: np.ndarray
    block_outputs: list[np.ndarray]
    embeddings: np.ndarray
    weights: dict[str, np.ndarray]


def backward(model: TinyTransformer, trace: ForwardTrace, targets: np.ndarray,
             n_rows: int | None = None) -> BackwardTrace:
    """Backpropagation: walk the forward pass in reverse and apply the chain rule at every step.

    Returns the gradient of the mean next-token loss, where `trace` is model.forward(inputs) and `targets[i]` is
    the right token after row i. For several sequences, pass the total number of rows and add up the gradients.
    """
    n_rows = len(targets) if n_rows is None else n_rows
    if trace.allowed.shape[0] != trace.allowed.shape[1]:
        raise ValueError("Backpropagate through a full forward pass, not through a KV-cache step.")
    grads = {name: np.zeros_like(w) for name, w in model.parameters().items()}
    d_logits = trace.probabilities.copy()
    d_logits[np.arange(len(targets)), targets] -= 1        # softmax + cross-entropy: probabilities − right answers
    d_logits /= n_rows
    grads["w_vocab"] = trace.hidden.T @ d_logits
    d_hidden = d_logits @ model.w_vocab.T
    d_out = layer_norm_backward(trace.blocks[-1].output, d_hidden)
    block_outputs = [d_out] * len(model.blocks)
    for b in reversed(range(len(model.blocks))):
        block, step, name = model.blocks[b], trace.blocks[b], f"block{b + 1}."
        block_outputs[b] = d_out
        block_input = trace.embeddings if b == 0 else trace.blocks[b - 1].output
        # Second half, in reverse: output = after_attention + ReLU(LN(after_attention) · W_in) · W_out
        grads[name + "w_out"] = step.ff_hidden.T @ d_out
        d_pre = (d_out @ block.w_out.T) * (step.ff_hidden > 0)
        grads[name + "w_in"] = step.ff_input.T @ d_pre
        d_after = d_out + layer_norm_backward(step.after_attention, d_pre @ block.w_in.T)
        # First half, in reverse: after_attention = x + concat(heads of LN(x)) · W_o
        attention = block.attention
        grads[name + "w_o"] = step.attention.joined.T @ d_after
        d_joined = d_after @ attention.w_o.T
        d_normalized = np.zeros_like(step.normalized)
        size = attention.w_q.shape[2]
        for h, head in enumerate(step.attention.heads):
            d_context = d_joined[:, h * size:(h + 1) * size]
            d_v = head.weights.T @ d_context
            d_weights = d_context @ head.v.T
            d_scores = head.weights * (d_weights - (d_weights * head.weights).sum(axis=-1, keepdims=True))
            d_scores /= np.sqrt(size)
            d_q, d_k = d_scores @ head.k, d_scores.T @ head.q
            grads[name + "w_q"][h] = step.normalized.T @ d_q
            grads[name + "w_k"][h] = step.normalized.T @ d_k
            grads[name + "w_v"][h] = step.normalized.T @ d_v
            d_normalized += d_q @ attention.w_q[h].T + d_k @ attention.w_k[h].T + d_v @ attention.w_v[h].T
        d_out = d_after + layer_norm_backward(block_input, d_normalized)
    np.add.at(grads["token_embeddings"], trace.ids, d_out)   # each row goes back to the row it was copied from
    grads["position_embeddings"][:len(trace.ids)] += d_out
    return BackwardTrace(d_logits, d_hidden, block_outputs, d_out, grads)


def train(model: TinyTransformer, sentences: tuple[str, ...] = EXAMPLES, steps: int = 200,
          learning_rate: float = 0.5) -> list[float]:
    """Gradient descent on every weight, using all sentences in each step. Returns the loss before each step."""
    sequences = [encode(sentence) for sentence in sentences]
    n_rows = sum(len(ids) - 1 for ids in sequences)
    params = model.parameters()
    history = []
    for _ in range(steps):
        total = {name: np.zeros_like(w) for name, w in params.items()}
        loss = 0.0
        for ids in sequences:
            trace = model.forward(ids[:-1])                  # inputs: every token but the last
            loss += next_token_loss(trace, ids[1:]).sum() / n_rows
            for name, grad in backward(model, trace, ids[1:], n_rows).weights.items():
                total[name] += grad
        history.append(float(loss))
        for name, w in params.items():
            w -= learning_rate * total[name]                 # one small step downhill for every weight
    return history
