"""
Byte-Pair Encoding (BPE) Tokenizer - From Scratch

WHY THIS EXISTS:
BPE is THE tokenization algorithm used by GPT, Claude, and most modern LLMs.
Understanding it explains why models behave the way they do.

THE SOLUTION:
- Start with characters, then iteratively merge frequent pairs
- "Hello" might become ['Hel', 'lo'] = 2 tokens instead of 5
- Common words become single tokens
- Rare words decompose into known subwords
- Balances vocabulary size with coverage

THE ALGORITHM:
1. Start with character-level tokens
2. Count all adjacent token pairs
3. Merge the most frequent pair into a new token
4. Repeat until vocabulary reaches target size

RUN THIS:
    python bpe_tokenizer.py

OBSERVE:
- How common words compress into single tokens
- How rare words still work via subword decomposition
- The dramatic reduction in token count
"""

from typing import List, Dict, Tuple
from collections import Counter
import json
import re


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer built from first principles.

    This is a simplified but functional implementation that shows
    exactly how the algorithm works.
    """

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.merges: List[Tuple[str, str]] = []  # Ordered merge rules
        self.vocab: Dict[str, int] = {}  # Token to ID mapping
        self.inverse_vocab: Dict[int, str] = {}  # ID to token mapping

    def _get_pairs(self, tokens: List[str]) -> Counter:
        """Count frequency of adjacent token pairs."""
        pairs = Counter()
        for i in range(len(tokens) - 1):
            pairs[(tokens[i], tokens[i + 1])] += 1
        return pairs

    def _merge_pair(self, tokens: List[str], pair: Tuple[str, str]) -> List[str]:
        """Merge all occurrences of a pair in the token list."""
        new_tokens = []
        i = 0
        while i < len(tokens):
            # Check if current position matches the pair
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                new_tokens.append(pair[0] + pair[1])  # Merge
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def train(self, text: str, verbose: bool = True):
        """
        Train the BPE tokenizer on a corpus.

        This is where the magic happens:
        1. Start with characters
        2. Find most common pair
        3. Merge it
        4. Repeat
        """
        if verbose:
            print("Training BPE Tokenizer...")
            print(f"Target vocab size: {self.vocab_size}")
            print()

        # Step 1: Initialize with character-level tokens
        # Add word boundary marker for better subword handling
        words = text.split()
        # Represent each word as a list of characters with end-of-word marker
        word_tokens = [list(word) + ['</w>'] for word in words]

        # Flatten for pair counting, but track word boundaries
        all_tokens = []
        for wt in word_tokens:
            all_tokens.extend(wt)
            all_tokens.append('<WORD_BOUNDARY>')

        # Build initial character vocabulary
        unique_chars = set(all_tokens) - {'<WORD_BOUNDARY>'}
        self.vocab = {char: idx for idx, char in enumerate(sorted(unique_chars))}

        if verbose:
            print(f"Initial vocabulary (characters): {len(self.vocab)} tokens")
            print(f"Sample: {list(self.vocab.keys())[:20]}...")
            print()

        # Step 2-4: Iteratively merge most common pairs
        num_merges = self.vocab_size - len(self.vocab)

        for merge_idx in range(num_merges):
            # Count pairs across all words
            pair_counts = Counter()
            for wt in word_tokens:
                pairs = self._get_pairs(wt)
                pair_counts.update(pairs)

            if not pair_counts:
                if verbose:
                    print(f"No more pairs to merge after {merge_idx} merges")
                break

            # Find most common pair
            best_pair = pair_counts.most_common(1)[0][0]
            best_count = pair_counts[best_pair]

            # Stop if pairs are too rare
            if best_count < 2:
                if verbose:
                    print(f"Stopping: best pair only appears {best_count} time(s)")
                break

            # Merge the pair in all words
            word_tokens = [self._merge_pair(wt, best_pair) for wt in word_tokens]

            # Add merged token to vocabulary
            merged_token = best_pair[0] + best_pair[1]
            self.vocab[merged_token] = len(self.vocab)
            self.merges.append(best_pair)

            if verbose and (merge_idx + 1) % 100 == 0:
                print(f"Merge {merge_idx + 1}: '{best_pair[0]}' + '{best_pair[1]}' → '{merged_token}' (count: {best_count})")

        # Build inverse vocabulary
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

        if verbose:
            print()
            print(f"Final vocabulary size: {len(self.vocab)} tokens")
            print(f"Number of merges learned: {len(self.merges)}")

    def encode(self, text: str) -> List[int]:
        """Tokenize text using learned BPE merges."""
        tokens = []

        for word in text.split():
            # Start with characters + end marker
            word_tokens = list(word) + ['</w>']

            # Apply merges in order
            for pair in self.merges:
                word_tokens = self._merge_pair(word_tokens, pair)

            # Convert to IDs
            for token in word_tokens:
                if token in self.vocab:
                    tokens.append(self.vocab[token])
                else:
                    # Unknown token - fall back to characters
                    for char in token:
                        tokens.append(self.vocab.get(char, 0))

        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text."""
        tokens = [self.inverse_vocab.get(id, '<UNK>') for id in token_ids]
        text = ''.join(tokens)
        # Remove end-of-word markers and clean up
        text = text.replace('</w>', ' ').strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Return the actual tokens (for visualization)."""
        all_tokens = []

        for word in text.split():
            word_tokens = list(word) + ['</w>']

            for pair in self.merges:
                word_tokens = self._merge_pair(word_tokens, pair)

            all_tokens.extend(word_tokens)

        return all_tokens


def demonstrate_bpe():
    """
    Show how BPE solves the problems of character-level tokenization.
    """
    print("=" * 60)
    print("BPE TOKENIZER: Byte-Pair Encoding from Scratch")
    print("=" * 60)
    print()

    # Training corpus - a mix of text to learn common patterns
    training_text = """
    The transformer architecture has revolutionized natural language processing.
    Attention mechanisms allow models to focus on relevant parts of the input.
    Language models predict the next token based on context.
    The quick brown fox jumps over the lazy dog.
    Hello world. Hello there. Hello everyone.
    Machine learning is transforming artificial intelligence.
    Deep learning neural networks process information efficiently.
    The model learns patterns from data through training.
    Natural language understanding requires semantic knowledge.
    Tokenization is the first step in text processing.
    """ * 10  # Repeat to get more training data

    # Train the tokenizer
    tokenizer = BPETokenizer(vocab_size=500)
    tokenizer.train(training_text, verbose=True)

    print()
    print("=" * 60)
    print("COMPARING BPE vs CHARACTER-LEVEL")
    print("=" * 60)
    print()

    test_cases = [
        "Hello",
        "Hello World",
        "The quick brown fox jumps over the lazy dog.",
        "AI is transforming the world.",
        "antidisestablishmentarianism",
        "12345",
        "Hello! How are you?",
        "The transformer architecture",  # Should compress well (in training data)
        "xyzzy plugh",  # Rare words - should fall back to characters
    ]

    print("TOKEN COUNT COMPARISON")
    print("-" * 50)
    print(f"{'Text':<40} {'Chars':>8} {'BPE':>8} {'Ratio':>8}")
    print("-" * 50)

    for text in test_cases:
        char_count = len(text)
        bpe_tokens = tokenizer.tokenize(text)
        bpe_count = len(bpe_tokens)
        ratio = char_count / bpe_count if bpe_count > 0 else 0

        # Truncate long text for display
        display_text = text[:37] + "..." if len(text) > 40 else text
        print(f"{display_text:<40} {char_count:>8} {bpe_count:>8} {ratio:>7.1f}x")

    print()
    print("TOKENIZATION DETAILS")
    print("-" * 50)

    for text in test_cases[:5]:
        bpe_tokens = tokenizer.tokenize(text)
        print(f"'{text}'")
        print(f"  → BPE tokens: {bpe_tokens}")
        print()

    print()
    print("THE KEY INSIGHT: SUBWORD DECOMPOSITION")
    print("-" * 50)

    # Show how BPE handles unknown words
    known_word = "transformer"
    unknown_word = "transformerific"

    print(f"Known word '{known_word}':")
    print(f"  → {tokenizer.tokenize(known_word)}")
    print()
    print(f"Unknown word '{unknown_word}':")
    print(f"  → {tokenizer.tokenize(unknown_word)}")
    print()
    print("Even words not in training data work!")
    print("BPE decomposes them into known subwords.")

    print()
    print("=" * 60)
    print("WHY THIS MATTERS FOR AGENTS")
    print("=" * 60)
    print("""
1. EFFICIENCY: Same information in fewer tokens = longer context

2. ROBUSTNESS: Novel words decompose into known subwords
   - "COVID-19" → ["CO", "VID", "-", "19", "</w>"]
   - Model can reason about new terms

3. CROSS-LINGUAL: BPE works across languages
   - Shared subwords enable transfer learning

4. WHY MODELS 'CAN'T COUNT LETTERS':
   - "strawberry" → ["straw", "berry", "</w>"]
   - The model never sees individual letters!
   - This isn't a bug - it's a tradeoff for efficiency

5. CONTEXT WINDOW:
   - 4096 tokens with BPE ≈ 3000-4000 words
   - 4096 tokens with characters ≈ 800 words
   - BPE gives you 4x more context!
""")

    # Save results for comparison
    results = {
        "tokenizer": "bpe",
        "vocab_size": len(tokenizer.vocab),
        "num_merges": len(tokenizer.merges),
        "test_results": [
            {
                "text": text,
                "char_count": len(text),
                "bpe_count": len(tokenizer.tokenize(text)),
                "bpe_tokens": tokenizer.tokenize(text)
            }
            for text in test_cases
        ],
        "sample_merges": [
            {"pair": list(m), "merged": m[0] + m[1]}
            for m in tokenizer.merges[:20]
        ]
    }

    with open("results/bpe_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/bpe_results.json")
    print("→ Next: Check results/comparison.md for the full analysis")


if __name__ == "__main__":
    demonstrate_bpe()
