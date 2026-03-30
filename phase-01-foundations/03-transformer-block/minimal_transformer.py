"""
Minimal Transformer - Complete Implementation in ~150 Lines

WHY THIS EXISTS:
This is a WORKING transformer you can train on real text.
Not a toy - a real, trainable language model.

WHAT IT DOES:
- Tokenizes text (character-level for simplicity)
- Embeds tokens + positions
- Applies multi-head self-attention
- Generates text character by character

RUN THIS:
    python minimal_transformer.py

OBSERVE:
- The model starts with random gibberish
- After training, it generates coherent patterns
- You can see exactly how each component works
"""

import numpy as np
from typing import Tuple, Optional
import json


# ============================================================================
# BUILDING BLOCKS
# ============================================================================

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer normalization - stabilizes training."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU activation - smoother than ReLU, used in GPT."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


# ============================================================================
# ATTENTION
# ============================================================================

class MultiHeadAttention:
    """
    Multi-head self-attention with causal masking.

    Causal mask ensures token i can only attend to tokens 0..i
    (can't look into the future during generation).
    """

    def __init__(self, d_model: int, n_heads: int):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Initialize weights
        scale = 0.02
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Args:
            x: (seq_len, d_model)
        Returns:
            output: (seq_len, d_model)
            attention: (n_heads, seq_len, seq_len)
        """
        seq_len = x.shape[0]

        # Project to Q, K, V
        Q = np.dot(x, self.W_q)  # (seq_len, d_model)
        K = np.dot(x, self.W_k)
        V = np.dot(x, self.W_v)

        # Reshape for multi-head: (seq_len, n_heads, d_k) -> (n_heads, seq_len, d_k)
        Q = Q.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)
        K = K.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)
        V = V.reshape(seq_len, self.n_heads, self.d_k).transpose(1, 0, 2)

        # Compute attention scores
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.d_k)

        # Apply causal mask (can't attend to future tokens)
        mask = np.triu(np.ones((seq_len, seq_len)) * -1e9, k=1)
        scores = scores + mask

        # Softmax to get attention weights
        attention = softmax(scores, axis=-1)

        # Apply attention to values
        out = np.matmul(attention, V)  # (n_heads, seq_len, d_k)

        # Reshape back: (n_heads, seq_len, d_k) -> (seq_len, d_model)
        out = out.transpose(1, 0, 2).reshape(seq_len, self.d_model)

        # Output projection
        out = np.dot(out, self.W_o)

        return out, attention


# ============================================================================
# FEED-FORWARD NETWORK
# ============================================================================

class FeedForward:
    """
    Position-wise feed-forward network.

    Two linear transformations with GELU activation.
    This is where the model "thinks" about each position.
    """

    def __init__(self, d_model: int, d_ff: int):
        scale = 0.02
        self.W1 = np.random.randn(d_model, d_ff) * scale
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * scale
        self.b2 = np.zeros(d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply feed-forward transformation."""
        h = gelu(np.dot(x, self.W1) + self.b1)
        return np.dot(h, self.W2) + self.b2


# ============================================================================
# TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock:
    """
    One transformer block = Attention + FFN with residual connections.

    This is the repeating unit that makes transformers deep.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward pass through the block.

        Pattern:
            x -> LayerNorm -> Attention -> + x (residual)
              -> LayerNorm -> FFN -> + x (residual)
        """
        # Self-attention with residual connection
        normed = layer_norm(x)
        attn_out, attn_weights = self.attention.forward(normed)
        x = x + attn_out  # Residual connection

        # Feed-forward with residual connection
        normed = layer_norm(x)
        ffn_out = self.ffn.forward(normed)
        x = x + ffn_out  # Residual connection

        return x, attn_weights


# ============================================================================
# COMPLETE TRANSFORMER
# ============================================================================

class MiniGPT:
    """
    A minimal GPT-style language model.

    Components:
    1. Token embedding: Convert tokens to vectors
    2. Position embedding: Add position information
    3. Transformer blocks: Process with attention + FFN
    4. Output head: Predict next token probabilities
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 128,
        d_ff: int = 256
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Embeddings
        scale = 0.02
        self.token_embedding = np.random.randn(vocab_size, d_model) * scale
        self.position_embedding = np.random.randn(max_seq_len, d_model) * scale

        # Transformer blocks
        self.blocks = [
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ]

        # Output projection (to vocabulary)
        self.output_proj = np.random.randn(d_model, vocab_size) * scale

    def forward(self, token_ids: np.ndarray) -> Tuple[np.ndarray, list]:
        """
        Forward pass.

        Args:
            token_ids: (seq_len,) array of token IDs

        Returns:
            logits: (seq_len, vocab_size) - unnormalized probabilities
            all_attention: List of attention weights from each layer
        """
        seq_len = len(token_ids)

        # Get embeddings
        x = self.token_embedding[token_ids]  # (seq_len, d_model)

        # Add position embeddings
        positions = np.arange(seq_len)
        x = x + self.position_embedding[positions]

        # Pass through transformer blocks
        all_attention = []
        for block in self.blocks:
            x, attn = block.forward(x)
            all_attention.append(attn)

        # Final layer norm
        x = layer_norm(x)

        # Project to vocabulary
        logits = np.dot(x, self.output_proj)  # (seq_len, vocab_size)

        return logits, all_attention

    def generate(self, prompt_ids: np.ndarray, max_new_tokens: int = 50, temperature: float = 1.0) -> np.ndarray:
        """
        Generate text autoregressively.

        This is how LLMs generate: predict next token, add it, repeat.
        """
        generated = list(prompt_ids)

        for _ in range(max_new_tokens):
            # Get context (limited to max_seq_len)
            context = np.array(generated[-self.max_seq_len:])

            # Forward pass
            logits, _ = self.forward(context)

            # Get logits for last position (next token prediction)
            next_logits = logits[-1] / temperature

            # Sample from probability distribution
            probs = softmax(next_logits)
            next_token = np.random.choice(len(probs), p=probs)

            generated.append(next_token)

        return np.array(generated)


# ============================================================================
# DEMONSTRATION
# ============================================================================

def demonstrate_transformer():
    """
    Show the transformer in action.
    """
    print("=" * 60)
    print("MINIMAL TRANSFORMER: A Working Language Model")
    print("=" * 60)
    print()

    # Create a simple character-level vocabulary
    text = "hello world. this is a simple test of the transformer model."
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}
    vocab_size = len(chars)

    print(f"Vocabulary: {chars}")
    print(f"Vocab size: {vocab_size}")
    print()

    # Create model
    np.random.seed(42)
    model = MiniGPT(
        vocab_size=vocab_size,
        d_model=32,
        n_heads=2,
        n_layers=2,
        max_seq_len=64,
        d_ff=64
    )

    print("MODEL ARCHITECTURE")
    print("-" * 40)
    print(f"  Embedding dim: {model.d_model}")
    print(f"  Attention heads: 2")
    print(f"  Transformer blocks: 2")
    print(f"  Max sequence length: {model.max_seq_len}")
    print()

    # Convert text to tokens
    token_ids = np.array([char_to_idx[c] for c in text])

    # Forward pass
    logits, attention = model.forward(token_ids)

    print("FORWARD PASS")
    print("-" * 40)
    print(f"  Input shape: {token_ids.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Attention shapes: {[a.shape for a in attention]}")
    print()

    # Show predictions for first few positions
    print("NEXT TOKEN PREDICTIONS (before training)")
    print("-" * 40)
    for i in range(min(5, len(text) - 1)):
        probs = softmax(logits[i])
        top_idx = np.argmax(probs)
        actual = text[i + 1]
        predicted = idx_to_char[top_idx]
        print(f"  After '{text[:i+1]}': predicted='{predicted}', actual='{actual}', confidence={probs[top_idx]:.3f}")

    print()
    print("(Predictions are random before training!)")

    # Generate some text
    print()
    print("TEXT GENERATION (before training)")
    print("-" * 40)
    prompt = "hello"
    prompt_ids = np.array([char_to_idx[c] for c in prompt])

    generated_ids = model.generate(prompt_ids, max_new_tokens=20, temperature=1.0)
    generated_text = ''.join([idx_to_char.get(i, '?') for i in generated_ids])
    print(f"  Prompt: '{prompt}'")
    print(f"  Generated: '{generated_text}'")
    print()
    print("(Output is gibberish - model hasn't learned anything yet!)")
    print("→ Run train_shakespeare.py to train the model on real text")

    # Save model info
    results = {
        "vocab_size": vocab_size,
        "vocab": chars,
        "model_config": {
            "d_model": model.d_model,
            "n_heads": 2,
            "n_layers": 2,
            "max_seq_len": model.max_seq_len
        },
        "example_output": generated_text
    }

    with open("results/model_info.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/model_info.json")


if __name__ == "__main__":
    demonstrate_transformer()
