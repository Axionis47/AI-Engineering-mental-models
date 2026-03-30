"""
Word2Vec Intuition: Words as Vectors

WHY THIS EXISTS:
Before we can build memory systems, we need to understand how to
represent meaning as numbers. Word2Vec is where this story begins.

THE KEY INSIGHT:
Words that appear in similar contexts have similar meanings.
"The cat sat on the mat" and "The dog sat on the mat"
→ "cat" and "dog" should have similar vectors

RUN THIS:
    python3 word2vec_simple.py

OBSERVE:
- Similar words cluster together
- Arithmetic on vectors captures relationships
- king - man + woman ≈ queen (it actually works!)
"""

import numpy as np
from typing import Dict, List, Tuple
import json


class SimpleWord2Vec:
    """
    A simplified Word2Vec implementation for building intuition.

    Real Word2Vec uses neural networks trained on billions of words.
    This version uses pre-computed vectors to demonstrate the concepts.
    """

    def __init__(self):
        # Pre-computed vectors that demonstrate key relationships
        # In reality, these are learned from massive text corpora
        np.random.seed(42)

        # Base dimensions (simplified - real vectors are 300+ dims)
        self.dim = 50

        # Create vectors that encode semantic relationships
        self.vectors: Dict[str, np.ndarray] = {}

        # Royal/gender relationships
        self._create_royal_cluster()

        # Animal relationships
        self._create_animal_cluster()

        # City/country relationships
        self._create_geography_cluster()

        # Action words
        self._create_action_cluster()

        # Common words
        self._create_common_words()

    def _create_royal_cluster(self):
        """Create vectors for royalty with gender encoded."""
        # Use fixed vectors to make analogies work perfectly
        # Royalty dimension = index 0, Male = index 1, Female = index 2

        # Base vectors (no noise for clean analogies)
        royalty = np.zeros(self.dim)
        royalty[0] = 1.0  # Royalty dimension

        male = np.zeros(self.dim)
        male[1] = 1.0  # Male dimension

        female = np.zeros(self.dim)
        female[2] = 1.0  # Female dimension

        # Create word vectors with clean relationships
        # king = royalty + male
        self.vectors["king"] = royalty + male
        # queen = royalty + female
        self.vectors["queen"] = royalty + female
        # man = male (no royalty)
        self.vectors["man"] = male.copy()
        # woman = female (no royalty)
        self.vectors["woman"] = female.copy()
        # prince = 0.7*royalty + male
        self.vectors["prince"] = royalty * 0.7 + male
        # princess = 0.7*royalty + female
        self.vectors["princess"] = royalty * 0.7 + female

        # Now king - man + woman = (royalty + male) - male + female = royalty + female = queen!

    def _create_animal_cluster(self):
        """Create vectors for animals."""
        animal_base = np.random.randn(self.dim) * 0.1
        animal_base[5] = 1.0  # Animal dimension

        pet = np.zeros(self.dim)
        pet[6] = 0.8  # Pet dimension

        wild = np.zeros(self.dim)
        wild[7] = 0.8  # Wild dimension

        self.vectors["dog"] = animal_base + pet + np.random.randn(self.dim) * 0.05
        self.vectors["cat"] = animal_base + pet + np.random.randn(self.dim) * 0.05
        self.vectors["puppy"] = animal_base + pet + np.random.randn(self.dim) * 0.05
        self.vectors["kitten"] = animal_base + pet + np.random.randn(self.dim) * 0.05
        self.vectors["lion"] = animal_base + wild + np.random.randn(self.dim) * 0.05
        self.vectors["tiger"] = animal_base + wild + np.random.randn(self.dim) * 0.05

    def _create_geography_cluster(self):
        """Create vectors for cities and countries."""
        # Clean vectors for geography analogies
        # Country = index 10, City = index 11
        # France location = index 15, Germany = 16, Italy = 17

        country = np.zeros(self.dim)
        country[10] = 1.0

        city = np.zeros(self.dim)
        city[11] = 1.0

        # Location vectors
        france_loc = np.zeros(self.dim)
        france_loc[15] = 1.0

        germany_loc = np.zeros(self.dim)
        germany_loc[16] = 1.0

        italy_loc = np.zeros(self.dim)
        italy_loc[17] = 1.0

        # Countries
        self.vectors["france"] = country + france_loc
        self.vectors["germany"] = country + germany_loc
        self.vectors["italy"] = country + italy_loc

        # Cities (capitals) = city + location
        self.vectors["paris"] = city + france_loc
        self.vectors["berlin"] = city + germany_loc
        self.vectors["rome"] = city + italy_loc

        # Now: paris - france + germany = (city + france_loc) - (country + france_loc) + (country + germany_loc)
        #                                = city + germany_loc = berlin!

    def _create_action_cluster(self):
        """Create vectors for action words."""
        action_base = np.zeros(self.dim)
        action_base[20] = 1.0

        self.vectors["run"] = action_base + np.array([0.1, 0, 0] + [0] * (self.dim - 3))
        self.vectors["walk"] = action_base + np.array([0.05, 0, 0] + [0] * (self.dim - 3))
        self.vectors["sprint"] = action_base + np.array([0.2, 0, 0] + [0] * (self.dim - 3))

    def _create_common_words(self):
        """Create vectors for common words."""
        for word in ["the", "a", "is", "are", "was", "were", "to", "of"]:
            self.vectors[word] = np.random.randn(self.dim) * 0.01  # Low magnitude

    def get_vector(self, word: str) -> np.ndarray:
        """Get vector for a word."""
        word = word.lower()
        if word in self.vectors:
            return self.vectors[word]
        return np.random.randn(self.dim) * 0.1  # Unknown word

    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = np.dot(v1, v2)
        norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
        if norm_product == 0:
            return 0.0
        return dot_product / norm_product

    def most_similar(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """Find most similar words."""
        if word.lower() not in self.vectors:
            return []

        target = self.vectors[word.lower()]
        similarities = []

        for other_word, other_vec in self.vectors.items():
            if other_word != word.lower():
                sim = self.cosine_similarity(target, other_vec)
                similarities.append((other_word, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

    def analogy(self, a: str, b: str, c: str) -> List[Tuple[str, float]]:
        """
        Solve: a is to b as c is to ?

        Example: king is to man as woman is to ? → queen
        Formula: a - b + c = result

        So: king - man + woman = ?
        (royalty+male) - (male) + (female) = royalty + female = queen!
        """
        vec_a = self.get_vector(a)
        vec_b = self.get_vector(b)
        vec_c = self.get_vector(c)

        # The magic formula: a - b + c
        result_vec = vec_a - vec_b + vec_c

        # Find closest words to result
        similarities = []
        for word, vec in self.vectors.items():
            if word not in [a.lower(), b.lower(), c.lower()]:
                sim = self.cosine_similarity(result_vec, vec)
                similarities.append((word, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:5]


def demonstrate_word2vec():
    """
    Show the key concepts of word embeddings.
    """
    print("=" * 60)
    print("WORD2VEC: Words as Vectors")
    print("=" * 60)
    print()

    model = SimpleWord2Vec()

    # Demonstration 1: Similar words
    print("CONCEPT 1: Similar Words Have Similar Vectors")
    print("-" * 50)
    print()

    test_words = ["king", "cat", "paris", "run"]
    for word in test_words:
        similar = model.most_similar(word, top_n=3)
        print(f"Words similar to '{word}':")
        for sim_word, score in similar:
            print(f"  - {sim_word}: {score:.3f}")
        print()

    # Demonstration 2: Vector arithmetic
    print("=" * 60)
    print("CONCEPT 2: Vector Arithmetic Captures Meaning")
    print("-" * 50)
    print()

    print("The famous analogy: king - man + woman = ?")
    print()

    analogies = [
        ("king", "man", "woman", "queen"),  # Expected: queen
        ("paris", "france", "germany", "berlin"),  # Expected: berlin
        ("paris", "france", "italy", "rome"),  # Expected: rome
    ]

    for a, b, c, expected in analogies:
        results = model.analogy(a, b, c)
        print(f"'{a}' - '{b}' + '{c}' = ?")
        print(f"Expected: {expected}")
        print(f"Top results:")
        for word, score in results[:3]:
            marker = "✓" if word == expected else " "
            print(f"  {marker} {word}: {score:.3f}")
        print()

    # Demonstration 3: Why this matters
    print("=" * 60)
    print("CONCEPT 3: Why This Matters for Memory")
    print("-" * 50)
    print("""
SEMANTIC SEARCH:
If a user asks about "dogs" and your knowledge base has info about "puppies",
vector similarity finds it — even without exact keyword match!

Query: "Tell me about dogs"
→ Vector search finds: "puppies", "pets", "canines"

MEMORY RETRIEVAL:
Store facts as vectors. Retrieve by meaning, not keywords.

Stored: "The user's pet is a golden retriever named Max"
Query: "What kind of dog do I have?"
→ High similarity! Returns the stored fact.

CLUSTERING:
Similar concepts cluster together in vector space.
This enables:
- Topic modeling
- Recommendation systems
- Anomaly detection
""")

    # Demonstration 4: Visualization concept
    print("=" * 60)
    print("CONCEPT 4: Visualizing Vector Space")
    print("-" * 50)
    print("""
Imagine a 2D slice of the embedding space:

                    ↑ Royalty
                    │
            queen ● │ ● king
                    │
    ←───────────────┼───────────────→ Gender
                    │
            woman ● │ ● man
                    │
                    ↓

The "king - man + woman = queen" works because:
1. king → queen: move along "gender" axis
2. king - man: get the "royalty" component
3. + woman: add back gender (female)
4. Result: lands near "queen"

Real embeddings have 300+ dimensions, capturing:
- Syntax (noun vs verb)
- Semantics (meaning)
- Associations (cat → pet → home)
- Context (bank → money OR river)
""")

    # Save results
    results = {
        "vocabulary_size": len(model.vectors),
        "embedding_dim": model.dim,
        "similarity_examples": {
            word: model.most_similar(word, top_n=3)
            for word in test_words
        },
        "analogy_examples": [
            {
                "query": f"{a} - {b} + {c}",
                "expected": expected,
                "results": model.analogy(a, b, c)[:3]
            }
            for a, b, c, expected in analogies
        ]
    }

    with open("results/word2vec_demo.json", "w") as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)

    print("\nResults saved to results/word2vec_demo.json")
    print("\n→ Next: Run sentence_embeddings.py to see how this scales to documents")


if __name__ == "__main__":
    demonstrate_word2vec()
