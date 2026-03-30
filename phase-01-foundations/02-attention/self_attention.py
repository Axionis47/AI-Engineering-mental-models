"""
Self-Attention Mechanism - From Scratch

WHY THIS EXISTS:
Self-attention is THE key innovation that makes Transformers work.
This implementation shows exactly how tokens "look at" each other.

THE SOLUTION:
- Every token can attend to every other token directly
- No information bottleneck through hidden states
- Attention weights show WHAT the model focuses on
- Fully parallelizable (unlike RNNs)

THE FORMULA:
    Attention(Q, K, V) = softmax(QK^T / √d_k) V

WHERE:
- Q (Query): "What am I looking for?"
- K (Key): "What do I contain?"
- V (Value): "What should I return?"

RUN THIS:
    python self_attention.py

OBSERVE:
- How attention scores are computed
- What the attention pattern looks like
- Why this solves the long-range dependency problem
"""

import numpy as np
from typing import Tuple, Optional
import json


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class SelfAttention:
    """
    Single-head self-attention mechanism from scratch.

    This is the core building block of Transformers.
    Understanding this = understanding modern LLMs.
    """

    def __init__(self, d_model: int, d_k: Optional[int] = None):
        """
        Args:
            d_model: Dimension of input embeddings
            d_k: Dimension of key/query vectors (default: d_model)
        """
        self.d_model = d_model
        self.d_k = d_k or d_model

        # Initialize projection matrices
        np.random.seed(42)
        self.W_q = np.random.randn(d_model, self.d_k) * 0.1  # Query projection
        self.W_k = np.random.randn(d_model, self.d_k) * 0.1  # Key projection
        self.W_v = np.random.randn(d_model, self.d_k) * 0.1  # Value projection

    def forward(self, x: np.ndarray, return_attention: bool = False) -> Tuple:
        """
        Compute self-attention.

        Args:
            x: Input tensor of shape (seq_len, d_model)
            return_attention: Whether to return attention weights

        Returns:
            output: Attended output of shape (seq_len, d_k)
            attention_weights: (optional) Attention matrix of shape (seq_len, seq_len)
        """
        seq_len = x.shape[0]

        # Step 1: Project inputs to Q, K, V
        # Each token gets its own query, key, and value vector
        Q = np.dot(x, self.W_q)  # (seq_len, d_k) - "What am I looking for?"
        K = np.dot(x, self.W_k)  # (seq_len, d_k) - "What do I contain?"
        V = np.dot(x, self.W_v)  # (seq_len, d_k) - "What should I return?"

        # Step 2: Compute attention scores
        # Score = how much should token i attend to token j?
        # scores[i, j] = Q[i] · K[j] (dot product)
        scores = np.dot(Q, K.T)  # (seq_len, seq_len)

        # Step 3: Scale by sqrt(d_k)
        # This prevents scores from getting too large (which would make softmax too peaked)
        scores = scores / np.sqrt(self.d_k)

        # Step 4: Apply softmax to get attention weights
        # attention_weights[i, j] = probability that token i attends to token j
        attention_weights = softmax(scores, axis=-1)  # (seq_len, seq_len)

        # Step 5: Weighted sum of values
        # output[i] = sum over j of (attention_weights[i, j] * V[j])
        output = np.dot(attention_weights, V)  # (seq_len, d_k)

        if return_attention:
            return output, attention_weights
        return output


def demonstrate_attention():
    """
    Show how self-attention works with a concrete example.
    """
    print("=" * 60)
    print("SELF-ATTENTION: The Core of Transformers")
    print("=" * 60)
    print()

    # Example sentence (we'll use simple embeddings for clarity)
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    seq_len = len(tokens)
    d_model = 8  # Small for visualization

    # Create simple "embeddings" (in practice, these are learned)
    np.random.seed(42)
    embeddings = np.random.randn(seq_len, d_model)

    # Create attention layer
    attention = SelfAttention(d_model)

    # Run attention
    output, attention_weights = attention.forward(embeddings, return_attention=True)

    print("INPUT SENTENCE:", " ".join(tokens))
    print()
    print("ATTENTION WEIGHTS MATRIX")
    print("-" * 50)
    print("(Row = query token, Column = key token)")
    print("Higher values = more attention")
    print()

    # Print header
    print("        ", end="")
    for token in tokens:
        print(f"{token:>8}", end="")
    print()
    print("        " + "-" * (8 * seq_len))

    # Print attention matrix
    for i, token in enumerate(tokens):
        print(f"{token:>6} |", end="")
        for j in range(seq_len):
            weight = attention_weights[i, j]
            # Visual indicator of attention strength
            if weight > 0.3:
                marker = "███"
            elif weight > 0.2:
                marker = "▓▓▓"
            elif weight > 0.1:
                marker = "▒▒▒"
            else:
                marker = "░░░"
            print(f" {weight:.2f}{marker[0]}", end="")
        print()

    print()
    print("INTERPRETING THE ATTENTION MATRIX")
    print("-" * 50)

    # Find the most attended-to token for each position
    for i, token in enumerate(tokens):
        top_attention_idx = np.argmax(attention_weights[i])
        top_attention_token = tokens[top_attention_idx]
        top_weight = attention_weights[i, top_attention_idx]
        print(f"'{token}' attends most to '{top_attention_token}' (weight: {top_weight:.3f})")

    print()
    print("THE BREAKTHROUGH: DIRECT CONNECTIONS")
    print("-" * 50)
    print("""
Notice how:
- 'mat' can directly attend to 'cat' (similar entities)
- 'the' tokens can attend to each other
- Every token has a direct path to every other token

In an RNN, 'mat' would need information to flow through:
  cat → sat → on → the → mat (5 steps!)

With attention, it's:
  cat → mat (1 step!)

This is why Transformers handle long-range dependencies better.
""")

    # Save results
    results = {
        "tokens": tokens,
        "attention_weights": attention_weights.tolist(),
        "attention_interpretation": [
            {
                "token": tokens[i],
                "top_attention": tokens[np.argmax(attention_weights[i])],
                "top_weight": float(attention_weights[i, np.argmax(attention_weights[i])])
            }
            for i in range(seq_len)
        ]
    }

    with open("results/attention_weights.json", "w") as f:
        json.dump(results, f, indent=2)

    return attention_weights, tokens


def demonstrate_query_key_value():
    """
    Explain the Q, K, V intuition with a real-world analogy.
    """
    print()
    print("=" * 60)
    print("UNDERSTANDING Q, K, V: The Library Analogy")
    print("=" * 60)
    print("""
Imagine a library:

QUERY (Q): Your search question
  "I want books about cats"

KEY (K): What each book claims to be about
  Book 1's key: "A story about a cat"
  Book 2's key: "History of ancient Rome"
  Book 3's key: "Cats and their behavior"

VALUE (V): The actual content of each book
  Book 1's value: [the full text of book 1]
  Book 2's value: [the full text of book 2]
  Book 3's value: [the full text of book 3]

ATTENTION PROCESS:
1. Compare your query to each book's key
   - Query · Key_1 = high score (both about cats!)
   - Query · Key_2 = low score (Rome ≠ cats)
   - Query · Key_3 = high score (cats!)

2. Softmax to get probabilities
   - Book 1: 45%
   - Book 2: 5%
   - Book 3: 50%

3. Return weighted average of values
   - output = 0.45 × Book1 + 0.05 × Book2 + 0.50 × Book3

The output is heavily influenced by the cat books,
with minimal contribution from the Roman history book.
""")


def demonstrate_multi_head_intuition():
    """
    Explain why we use multiple attention heads.
    """
    print()
    print("=" * 60)
    print("MULTI-HEAD ATTENTION: Different Perspectives")
    print("=" * 60)
    print("""
One attention head learns ONE type of relationship.

Example sentence: "The cat sat on the mat because it was tired."

Head 1 might learn: Subject-verb relationships
  "cat" → "sat"
  "it" → "was"

Head 2 might learn: Coreference (what 'it' refers to)
  "it" → "cat"

Head 3 might learn: Prepositional attachments
  "sat" → "on"
  "on" → "mat"

Head 4 might learn: Causal relationships
  "sat" → "because"
  "because" → "tired"

By having MULTIPLE heads:
- Each head specializes in different patterns
- Combined, they capture rich linguistic structure
- GPT-4 has 96 attention heads per layer!

This is why Transformers are so powerful:
They learn MULTIPLE ways to relate tokens simultaneously.
""")


def demonstrate_positional_importance():
    """
    Show why positional encoding is needed.
    """
    print()
    print("=" * 60)
    print("THE MISSING PIECE: Position")
    print("=" * 60)
    print("""
Attention has a problem: it's PERMUTATION INVARIANT.

"The cat sat on the mat" and "mat the on sat cat The"
produce the SAME attention patterns!

Attention only looks at WHAT tokens are, not WHERE they are.

SOLUTION: Positional Encoding
- Add position information to embeddings
- "cat at position 2" ≠ "cat at position 5"
- Common approaches:
  1. Learned positions (GPT)
  2. Sinusoidal functions (original Transformer)
  3. Relative positions (T5, ALiBi)
  4. Rotary embeddings (LLaMA, Claude)

Without positional encoding, the model couldn't tell:
- "Dog bites man" from "Man bites dog"
- Word order would be meaningless!
""")


if __name__ == "__main__":
    attention_weights, tokens = demonstrate_attention()
    demonstrate_query_key_value()
    demonstrate_multi_head_intuition()
    demonstrate_positional_importance()

    print()
    print("=" * 60)
    print("SUMMARY: Why Attention Matters for Agents")
    print("=" * 60)
    print("""
1. LONG CONTEXT: Agents need to remember instructions from the
   beginning of a conversation. Attention allows direct access.

2. TOOL SELECTION: When deciding which tool to use, the model
   attends to both the user request AND the tool descriptions.

3. REASONING: Chain-of-thought works because the model can
   attend back to earlier reasoning steps.

4. MULTI-TURN: In conversations, the model attends to relevant
   parts of history, not just the last message.

→ Next: See results/visualization.md for attention heatmaps
→ Then: Build a full Transformer in 03-transformer-block/
""")
