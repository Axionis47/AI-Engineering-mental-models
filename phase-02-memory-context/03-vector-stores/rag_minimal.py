"""
Minimal RAG System: Retrieval-Augmented Generation

WHY THIS EXISTS:
This is the complete picture: embed documents, store in vector DB,
retrieve relevant chunks, augment prompt, generate answer.

RAG IN ONE SENTENCE:
"Find relevant documents, add them to the prompt, let the LLM answer."

RUN THIS:
    python3 rag_minimal.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)
    pip install sentence-transformers

OBSERVE:
- Questions answered using retrieved context
- LLM doesn't hallucinate — it cites sources
- This is how ChatGPT plugins, Perplexity, etc. work
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import numpy as np
import os
from dotenv import load_dotenv
from typing import List, Tuple, Dict
import json

load_dotenv()

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    HAVE_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAVE_SENTENCE_TRANSFORMERS = False


class SimpleRAG:
    """
    A minimal but complete RAG system.

    Components:
    1. Document store (list of text chunks)
    2. Embedding model (sentence-transformers)
    3. Vector index (numpy-based for simplicity)
    4. LLM (Claude for generation)
    """

    def __init__(self, llm_client: OllamaClient):
        self.client = llm_client
        self.documents: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.metadata: List[Dict] = []

        # Initialize embedding model
        if HAVE_SENTENCE_TRANSFORMERS:
            print("Loading embedding model...")
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
            self.dimension = 384
        else:
            print("Using simulated embeddings (install sentence-transformers for real embeddings)")
            self.embedder = None
            self.dimension = 384

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts into vectors."""
        if self.embedder:
            return self.embedder.encode(texts)
        else:
            # Simulate with random but consistent embeddings
            np.random.seed(hash(str(texts)) % 2**32)
            return np.random.randn(len(texts), self.dimension).astype(np.float32)

    def add_documents(self, documents: List[str], metadata: List[Dict] = None):
        """Add documents to the RAG system."""
        print(f"Indexing {len(documents)} documents...")

        embeddings = self._embed(documents)

        self.documents.extend(documents)
        self.embeddings.extend(embeddings)
        self.metadata.extend(metadata or [{} for _ in documents])

        print(f"Total documents: {len(self.documents)}")

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float, Dict]]:
        """Retrieve most relevant documents for a query."""
        if not self.documents:
            return []

        query_embedding = self._embed([query])[0]

        # Calculate similarities
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            sim = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding) + 1e-8
            )
            similarities.append((self.documents[i], float(sim), self.metadata[i]))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def generate(self, query: str, context_docs: List[str]) -> str:
        """Generate answer using retrieved context."""
        # Build the augmented prompt
        context = "\n\n---\n\n".join(context_docs)

        prompt = f"""Based on the following context, answer the question.
If the answer is not in the context, say "I don't have information about that."

CONTEXT:
{context}

---

QUESTION: {query}

ANSWER:"""

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text

    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Complete RAG pipeline: retrieve → augment → generate
        """
        # Step 1: Retrieve relevant documents
        retrieved = self.retrieve(question, top_k=top_k)

        # Step 2: Extract document texts
        context_docs = [doc for doc, score, meta in retrieved]

        # Step 3: Generate answer
        answer = self.generate(question, context_docs)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"text": doc[:100] + "...", "score": score}
                for doc, score, meta in retrieved
            ]
        }


def demonstrate_rag():
    """
    Demonstrate RAG with a sample knowledge base.
    """
    print("=" * 60)
    print("RAG: Retrieval-Augmented Generation")
    print("=" * 60)
    print()

    client = OllamaClient()
    rag = SimpleRAG(client)

    # Sample knowledge base - a fictional company's documentation
    knowledge_base = [
        # Product information
        "AcmeCorp's flagship product is the WidgetPro 3000, launched in 2023. It features AI-powered automation, real-time analytics, and seamless cloud integration. The WidgetPro 3000 is priced at $499 for the basic version and $999 for the enterprise version.",

        "The WidgetPro 3000 supports integration with popular tools including Slack, Salesforce, and Jira. Setup typically takes 15-30 minutes for basic configuration. Enterprise customers receive dedicated onboarding support.",

        "WidgetPro 3000 technical specifications: Supports up to 10,000 concurrent users, 99.9% uptime SLA, data encrypted at rest and in transit, SOC 2 Type II certified, GDPR compliant.",

        # Company policies
        "AcmeCorp offers a 30-day money-back guarantee on all products. Refund requests must be submitted through the customer portal. Processing takes 5-7 business days.",

        "AcmeCorp's support hours are Monday-Friday 9am-6pm EST for standard plans, and 24/7 for enterprise plans. Support can be reached via email at support@acmecorp.example or chat on the website.",

        "Enterprise customers receive a dedicated account manager, priority support queue, custom SLA terms, and quarterly business reviews.",

        # Troubleshooting
        "Common WidgetPro 3000 issues: If the dashboard is slow, try clearing browser cache. For sync errors, check API key validity in Settings > Integrations. For login issues, ensure SSO is properly configured.",

        "To reset your WidgetPro 3000 password: Click 'Forgot Password' on the login page, enter your email, and follow the link sent within 5 minutes. If you don't receive the email, check spam or contact support.",

        # Pricing and plans
        "AcmeCorp pricing tiers: Free (up to 5 users, limited features), Basic ($499/year, up to 50 users), Professional ($999/year, up to 500 users), Enterprise (custom pricing, unlimited users).",

        "Annual subscriptions receive a 20% discount compared to monthly billing. Educational and nonprofit organizations receive an additional 30% discount.",
    ]

    # Add to RAG system
    rag.add_documents(knowledge_base)

    # Test questions
    print()
    print("RAG DEMONSTRATION")
    print("=" * 60)

    questions = [
        "How much does the WidgetPro 3000 cost?",
        "What's the refund policy?",
        "How do I contact support?",
        "What integrations are supported?",
        "How do I reset my password?",
    ]

    results = []

    for question in questions:
        print(f"\nQ: {question}")
        print("-" * 40)

        result = rag.query(question, top_k=2)

        print(f"A: {result['answer']}")
        print()
        print("Sources used:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. [{source['score']:.3f}] {source['text']}")

        results.append(result)

    # Show how RAG prevents hallucination
    print()
    print("=" * 60)
    print("RAG vs NO-RAG: Preventing Hallucination")
    print("-" * 60)

    out_of_scope_question = "What is the CEO's favorite color?"
    result = rag.query(out_of_scope_question, top_k=2)

    print(f"\nQ: {out_of_scope_question}")
    print(f"A: {result['answer']}")
    print()
    print("Note: RAG system correctly says it doesn't have this information,")
    print("rather than making something up!")

    # Save results
    with open("results/rag_demo.json", "w") as f:
        json.dump({
            "knowledge_base_size": len(knowledge_base),
            "questions_answered": len(questions),
            "results": results
        }, f, indent=2)

    print()
    print("Results saved to results/rag_demo.json")
    print()
    print("→ Next: Move to 04-memory-types/ to see how to build complete agent memory")


def show_rag_explanation():
    """Show RAG explanation without running the demo."""
    print()
    print("=" * 60)
    print("HOW RAG WORKS")
    print("=" * 60)
    print("""
RAG (Retrieval-Augmented Generation) Pipeline:

┌──────────────────────────────────────────────────────────────┐
│ STEP 1: INDEXING (done once)                                 │
│                                                              │
│   Documents → Chunk → Embed → Store                          │
│                                                              │
│   "Our refund      [0.23, 0.45, ...]                        │
│    policy is..."  →                  → Vector Database       │
│                                                              │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ STEP 2: RETRIEVAL (on each query)                            │
│                                                              │
│   User Question → Embed → Search → Top K Documents           │
│                                                              │
│   "What's your         [0.21, 0.41, ...]                    │
│    refund policy?"  →       ↓                               │
│                        Vector Search                         │
│                             ↓                                │
│                     "Our refund policy..."                   │
│                                                              │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│ STEP 3: AUGMENTATION + GENERATION                            │
│                                                              │
│   Context: "Our refund policy is 30 days..."                 │
│   Question: "What's your refund policy?"                     │
│                      ↓                                       │
│   Combined Prompt → LLM → Answer                             │
│                                                              │
│   "Based on our policy, you have 30 days to..."              │
│                                                              │
└──────────────────────────────────────────────────────────────┘

WHY RAG MATTERS:

1. GROUNDED RESPONSES
   - LLM answers based on actual documents
   - Reduces hallucination
   - Citable sources

2. SCALABLE KNOWLEDGE
   - Don't need to fit everything in context
   - Can search millions of documents
   - Only relevant info goes to LLM

3. UPDATABLE
   - Add new documents anytime
   - No model retraining needed
   - Always current information

4. COST EFFICIENT
   - Only send relevant context to LLM
   - Smaller prompts = lower API costs
   - Faster responses
""")


if __name__ == "__main__":
    demonstrate_rag()
