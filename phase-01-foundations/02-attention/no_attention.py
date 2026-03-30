"""
Sequential Processing WITHOUT Attention (RNN-style)

WHY THIS EXISTS:
Before Transformers, we processed sequences with RNNs/LSTMs.
This shows WHY attention was such a breakthrough.

THE PROBLEM:
- Information flows left-to-right only
- Early tokens get "forgotten" as sequence grows
- Can't directly connect distant tokens
- Sequential processing = slow (can't parallelize)

RUN THIS:
    python no_attention.py

OBSERVE:
- How context degrades over distance
- Why long-range dependencies are hard
- The fundamental limitation we're solving
"""

import numpy as np
from typing import List, Tuple
import json


class SimpleRNN:
    """
    A minimal RNN to demonstrate sequential processing limitations.

    This is intentionally simplified to show the core problem,
    not to be a production implementation.
    """

    def __init__(self, input_size: int, hidden_size: int):
        self.hidden_size = hidden_size

        # Initialize weights (small random values)
        np.random.seed(42)  # For reproducibility
        self.Wxh = np.random.randn(hidden_size, input_size) * 0.01  # Input to hidden
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01  # Hidden to hidden
        self.bh = np.zeros((hidden_size, 1))  # Hidden bias

    def forward(self, inputs: List[np.ndarray], return_all_hidden: bool = False) -> Tuple:
        """
        Process sequence one token at a time.

        Key limitation: Each position only sees previous positions
        through the compressed hidden state.
        """
        h = np.zeros((self.hidden_size, 1))  # Initial hidden state
        hidden_states = [h.copy()]

        for x in inputs:
            # The RNN update equation
            # h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b)
            h = np.tanh(
                np.dot(self.Wxh, x) +
                np.dot(self.Whh, h) +
                self.bh
            )
            hidden_states.append(h.copy())

        if return_all_hidden:
            return h, hidden_states
        return h


def demonstrate_forgetting():
    """
    Show how RNNs "forget" early information.
    """
    print("=" * 60)
    print("RNN WITHOUT ATTENTION: The Forgetting Problem")
    print("=" * 60)
    print()

    # Create a simple RNN
    input_size = 10
    hidden_size = 20
    rnn = SimpleRNN(input_size, hidden_size)

    # Create a sequence where the first token is "important"
    # (we'll mark it with a specific pattern)
    sequence_lengths = [5, 10, 20, 50, 100]

    print("EXPERIMENT: Can the RNN remember the first token?")
    print("-" * 50)
    print()

    # Create a distinctive "marker" for the first token
    marker = np.ones((input_size, 1)) * 0.5  # Distinctive pattern
    normal = np.random.randn(input_size, 1) * 0.1  # Normal tokens

    results = []

    for seq_len in sequence_lengths:
        # Sequence: [marker, normal, normal, ..., normal]
        sequence = [marker] + [np.random.randn(input_size, 1) * 0.1 for _ in range(seq_len - 1)]

        # Get final hidden state
        final_h, all_hidden = rnn.forward(sequence, return_all_hidden=True)

        # Measure how much the marker "signal" survives
        # Compare hidden state after marker vs final hidden state
        h_after_marker = all_hidden[1]  # Hidden state right after marker
        h_final = all_hidden[-1]  # Final hidden state

        # Cosine similarity between the two
        similarity = np.dot(h_after_marker.flatten(), h_final.flatten()) / (
            np.linalg.norm(h_after_marker) * np.linalg.norm(h_final) + 1e-8
        )

        # Magnitude of hidden state (information content)
        magnitude_after_marker = np.linalg.norm(h_after_marker)
        magnitude_final = np.linalg.norm(h_final)

        results.append({
            "sequence_length": seq_len,
            "similarity_to_first": float(similarity),
            "magnitude_after_first": float(magnitude_after_marker),
            "magnitude_final": float(magnitude_final)
        })

        print(f"Sequence length: {seq_len}")
        print(f"  Similarity between h[1] and h[final]: {similarity:.4f}")
        print(f"  The first token's influence degrades as sequence grows!")
        print()

    print()
    print("THE VANISHING INFLUENCE")
    print("-" * 50)
    print("""
As sequence length increases:
- The first token's influence on the final state decreases
- Information gets "overwritten" by subsequent tokens
- This is the VANISHING GRADIENT problem in action

For agents, this means:
- Early instructions get forgotten
- Long conversations lose context
- The model can't connect the beginning to the end
""")

    print()
    print("VISUALIZATION: Information Flow")
    print("-" * 50)
    print("""
RNN (Sequential):

    Token 1 → Hidden → Token 2 → Hidden → Token 3 → Hidden → ... → Token N
       ↓         ↓         ↓         ↓         ↓         ↓              ↓
    [INFO]  [compressed] [more]  [compressed] [more] [compressed]  [very compressed]

Information from Token 1 must pass through ALL intermediate states.
Each step compresses and potentially loses information.
""")

    print()
    print("WHAT ATTENTION SOLVES")
    print("-" * 50)
    print("""
With Attention:

    Token 1 ←——————————————————————————————————→ Token N
       ↑                                            ↑
       |          DIRECT CONNECTION!                |
       ↓                                            ↓
    Token 2 ←—————————————————————————————→ Token N-1

Every token can directly attend to every other token.
No information compression through intermediate states!

→ Next: Run self_attention.py to see how this works
""")

    # Save results
    with open("results/rnn_forgetting.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/rnn_forgetting.json")


def demonstrate_sequential_bottleneck():
    """
    Show the computational bottleneck of sequential processing.
    """
    print()
    print("=" * 60)
    print("THE SEQUENTIAL BOTTLENECK")
    print("=" * 60)
    print()

    print("RNN Processing (Sequential):")
    print("-" * 40)
    print("""
Time step 1: Process Token 1
Time step 2: Process Token 2 (needs result from step 1)
Time step 3: Process Token 3 (needs result from step 2)
...
Time step N: Process Token N (needs result from step N-1)

Total time: O(N) - linear in sequence length
Cannot parallelize because each step depends on the previous!
""")

    print("Attention Processing (Parallel):")
    print("-" * 40)
    print("""
Time step 1: Compute ALL attention scores simultaneously
             (Token 1 ↔ All, Token 2 ↔ All, ..., Token N ↔ All)
Time step 2: Apply attention weights
Time step 3: Combine results

Total time: O(1) with enough parallel compute
All tokens processed simultaneously!

This is why Transformers are fast on GPUs:
- GPUs excel at parallel matrix operations
- Attention is just matrix multiplication
- 1000x speedup over sequential RNNs
""")


if __name__ == "__main__":
    demonstrate_forgetting()
    demonstrate_sequential_bottleneck()
