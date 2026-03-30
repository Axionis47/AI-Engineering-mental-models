# Capstone Architecture

```mermaid
flowchart LR
    U[User] --> A[CapstoneAgent]
    A --> C[Context Assembly]
    A --> T[Tool Router]
    T --> R[search_docs]
    T --> K[calculator]
    A --> M[Memory Store]
    R --> D[Docs]
    A --> E[Eval Harness]
```

## Key Design Choices

- Tools are local and deterministic
- Retrieval uses local embeddings
- Memory is simple but explicit
- Context budget is enforced
