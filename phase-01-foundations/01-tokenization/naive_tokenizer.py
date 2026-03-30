"""
Naive Tokenizer: Character-Level Tokenization

WHY THIS EXISTS:
This is the simplest possible tokenizer - split text into individual characters.
Run this first to understand WHY we need something better.

THE PROBLEM:
- "Hello" becomes ['H', 'e', 'l', 'l', 'o'] = 5 tokens
- Every character is processed separately
- No concept of words, meaning, or structure
- Context window fills up 5x faster than necessary
- The model must learn that 'H' + 'e' + 'l' + 'l' + 'o' = "Hello"

RUN THIS:
    python naive_tokenizer.py

OBSERVE:
- Token count explodes for simple text
- No semantic meaning preserved
- This is why ChatGPT "can't count letters" - it doesn't see letters!
"""

from dataclasses import dataclass
from typing import List, Dict
import json


@dataclass
class NaiveTokenizer:
    """
    Character-level tokenizer.

    This is intentionally simple to show the limitations.
    Real systems don't use this - but understanding WHY is crucial.
    """

    def __init__(self):
        # Build vocabulary from ASCII printable characters
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}

        # Special tokens
        self.char_to_id['<PAD>'] = 0
        self.char_to_id['<UNK>'] = 1
        self.id_to_char[0] = '<PAD>'
        self.id_to_char[1] = '<UNK>'

        # Add printable ASCII characters
        for i, char in enumerate(range(32, 127)):  # Printable ASCII
            self.char_to_id[chr(char)] = i + 2
            self.id_to_char[i + 2] = chr(char)

    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs (one per character)."""
        return [
            self.char_to_id.get(char, self.char_to_id['<UNK>'])
            for char in text
        ]

    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text."""
        return ''.join(
            self.id_to_char.get(id, '<UNK>')
            for id in token_ids
        )

    def tokenize(self, text: str) -> List[str]:
        """Split text into tokens (characters)."""
        return list(text)

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)


def demonstrate_problems():
    """
    Show exactly why character-level tokenization fails for LLMs.
    """
    tokenizer = NaiveTokenizer()

    print("=" * 60)
    print("NAIVE TOKENIZER: Character-Level Tokenization")
    print("=" * 60)
    print()

    # Test cases that expose the problems
    test_cases = [
        "Hello",
        "Hello World",
        "The quick brown fox jumps over the lazy dog.",
        "AI is transforming the world.",
        "antidisestablishmentarianism",  # Long word
        "12345",  # Numbers
        "Hello! How are you?",
    ]

    print("PROBLEM 1: Token Count Explosion")
    print("-" * 40)
    for text in test_cases:
        tokens = tokenizer.tokenize(text)
        print(f"'{text}'")
        print(f"  → {len(tokens)} tokens: {tokens[:20]}{'...' if len(tokens) > 20 else ''}")
        print()

    print()
    print("PROBLEM 2: No Semantic Meaning")
    print("-" * 40)

    # "Cat" and "car" share 2/3 characters but mean completely different things
    words = ["cat", "car", "bat"]
    print("These words share most characters but have different meanings:")
    for word in words:
        tokens = tokenizer.tokenize(word)
        ids = tokenizer.encode(word)
        print(f"  '{word}' → tokens: {tokens}, ids: {ids}")

    print("\n  The model sees 'cat' and 'car' as 66% similar based on shared characters.")
    print("  This is fundamentally wrong - they're completely different concepts!")

    print()
    print("PROBLEM 3: Context Window Waste")
    print("-" * 40)

    sentence = "The transformer architecture revolutionized natural language processing."
    char_tokens = len(tokenizer.tokenize(sentence))
    word_count = len(sentence.split())

    print(f"Sentence: '{sentence}'")
    print(f"  Word count: {word_count}")
    print(f"  Character tokens: {char_tokens}")
    print(f"  Ratio: {char_tokens / word_count:.1f}x more tokens than words")
    print()
    print("  With a 4096 token context window:")
    print(f"    - Character-level: ~{4096 // (char_tokens / word_count):.0f} words")
    print(f"    - Word-level: ~4096 words")
    print("  Character tokenization wastes 80%+ of your context window!")

    print()
    print("PROBLEM 4: The 'Count Letters' Problem")
    print("-" * 40)

    word = "strawberry"
    tokens = tokenizer.tokenize(word)
    print(f"Question: How many 'r's are in '{word}'?")
    print(f"Tokens seen by model: {tokens}")
    print()
    print("  The model doesn't 'see' letters - it sees tokens!")
    print("  With subword tokenization, 'strawberry' might be ['straw', 'berry']")
    print("  The model never sees individual letters to count them.")

    print()
    print("=" * 60)
    print("CONCLUSION: Character-level tokenization is inefficient and")
    print("loses semantic information. We need something smarter.")
    print("→ Next: Run bpe_tokenizer.py to see the solution")
    print("=" * 60)

    # Save results for comparison
    results = {
        "tokenizer": "naive_character_level",
        "vocab_size": tokenizer.vocab_size,
        "test_results": [
            {"text": text, "token_count": len(tokenizer.tokenize(text))}
            for text in test_cases
        ]
    }

    with open("results/naive_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/naive_results.json")


if __name__ == "__main__":
    demonstrate_problems()
