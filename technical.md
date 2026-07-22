# Technical Architecture: Secure RAG Engine with Cosine Similarity Reranking and RBAC

This document outlines the technical architecture, mathematical concepts, and implementation details of the Secure Retrieval-Augmented Generation (RAG) Engine deployed at Northstar Manufacturing Pte. Ltd.

---

## 1. Architectural Overview

The Secure RAG Engine is designed to answer employee queries using internal company documents while enforcing strict security constraints. It goes beyond simple vector database searches by integrating:
1. **Pre-Retrieval Vector Search** (using L2 distance in Chroma DB).
2. **On-the-Fly Vector Embedding Extraction**.
3. **Custom Cosine Similarity Reranking** (overriding database distance metrics).
4. **Multi-tiered Role-Based Access Control (RBAC)** (checked at the retrieval level).
5. **Active Security Interception** (refusing questions targeted at unauthorized high-relevance chunks).
6. **Generative LLM Context Compilation** with safety phrase scrubbing.

```
       [ User Query + Profile ]
                  │
                  ▼
         [ Vector Embedding ] ──(nomic-embed-text)──► [ Query Vector ]
                  │
                  ▼
         [ Chroma DB Query ]  ──(Top 10 L2 Search)──► [ Stored Embeddings ]
                  │
                  ▼
    [ Cosine Similarity Reranker ] ──(Recalculates exact Cosine Score)
                  │
                  ▼
     [ Security / RBAC Evaluation ] 
      ├── Clearance Hierarchy Check
      ├── Allowed Users & Groups Check
      └── "All Employees" & External User Filters
                  │
                  ├───► [ High-Relevance Unauthorized Chunk? ] ──► [ Intercept & Refuse ]
                  │
                  ▼
     [ Semantic Threshold Filtering ] (Score >= 0.52)
                  │
                  ▼
    [ Context Compiler & Scrubbing ] (Max top-K chunks)
                  │
                  ▼
         [ Response Generator ] ──(Ollama: llama3.2)──► [ User Response ]
```

---

## 2. Core RAG Pipeline Components

The engine leverages a modular tech stack centered on local open-weights AI and a high-performance vector database.

* **Embedding Model**: `nomic-embed-text` via Ollama. It outputs 768-dimensional dense vector representations optimized for long-document search and semantic similarity.
* **Vector Database**: `Chroma DB` (`chromadb.PersistentClient`). Document chunks and metadata are stored in a persistent directory, with high-dimensional index search backed by `langchain`.
* **Generator Model**: `llama3.2` via Ollama. This local LLM acts as the secure reader, answering queries using strictly compiled, authorized context.

---

## 3. The Custom Semantic Reranker

While Chroma DB natively performs vector searches using **L2 squared distance**, distance alone does not fully reflect directional semantic alignment. To achieve highly precise ranking, the system extracts the full vector embeddings from the database for the top 10 candidates and calculates the **normalized Cosine Similarity** on-the-fly.

### Mathematical Implementation

Cosine similarity measures the cosine of the angle between two multi-dimensional vectors. It is bounded between $-1.0$ and $1.0$, where $1.0$ indicates identical directional alignment.

The formula is defined as:

$$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

In `rag_engine.py`, this is implemented natively without heavy external libraries:

```python
def dot_product(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def magnitude(v):
    return sum(x**2 for x in v) ** 0.5

def cosine_similarity(v1, v2):
    mag1 = magnitude(v1)
    mag2 = magnitude(v2)
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product(v1, v2) / (mag1 * mag2)
```

### Reranking and Filtering Logic

1. **Extraction**: The engine queries Chroma DB for 10 initial candidates, requesting vectors, text, metadata, and L2 distances:
   ```python
   db_results = collection.query(
       query_embeddings=[query_vector],
       n_results=10,
       include=["documents", "metadatas", "embeddings", "distances"]
   )
   ```
2. **Re-scoring**: For each candidate, it computes the exact Cosine Similarity against the query vector.
3. **Sorting**: The candidates are sorted in descending order of their Cosine Similarity scores:
   ```python
   candidates_reranked = sorted(candidates, key=lambda x: x["cosine_score"], reverse=True)
   ```
4. **Thresholding**: Chunks with a Cosine Similarity score below the semantic threshold (default: `0.52`) are dropped. This prevents completely unrelated documents from leaking into the prompt context and polluting generation.

---

## 4. Multi-Tiered Pre-Retrieval RBAC

Data confidentiality is maintained through a custom compliance checking module implemented in `security.py`. Every chunk retrieved from the vector database is evaluated against the user's profile before compilation.

### Rule 1: Classification Hierarchy

The organization maintains four security classification levels. A user's clearance level must be greater than or equal to the chunk's classification level:

$$\text{User Clearance Level} \ge \text{Chunk Classification Level}$$

The hierarchy mapping is structured as follows:

| Classification | Numerical Level |
| :--- | :--- |
| **Public** | 1 |
| **Internal** | 2 |
| **Confidential** | 3 |
| **Restricted** | 4 |

If a user with `Internal` clearance (Level 2) tries to query a chunk classified as `Confidential` (Level 3), the chunk is strictly blocked.

### Rule 2: Explicit Individual Bypass (`allowed_users`)

If a chunk contains a metadata field `allowed_users` (comma-separated string), the engine checks if the user's `user_id` is explicitly in that list (case-insensitive, trimmed). If a match is found, the user is authorized immediately, bypassing the group restrictions (though clearance hierarchy still applies).

### Rule 3: Group Constraints (`allowed_groups`)

If `allowed_groups` is populated:
1. The engine checks if the user's group list intersects with the allowed groups.
2. If the user's groups contain at least one matching allowed group, access is permitted.

### Rule 4: "All Employees" and External User Exclusion

* The special group string `"All Employees"` in metadata allows access to all standard employees.
* However, **External Contractors** (users with `external` in their group list, or a `user_id` of `EXT-9001`) are strictly forbidden from accessing any section requiring `"All Employees"` or missing specific group constraints.

---

## 5. Active Unauthorized Breach Interception

Traditional RAG systems simply drop unauthorized chunks and generate an answer from whatever is left. However, this silent omission can create security blind spots or reveal information through the absence of details.

Our Secure RAG Engine implements an **Active Interception Mechanism**:

1. **Detection**: If a user queries the system, and the reranker finds an unauthorized chunk above the semantic threshold, it analyzes its relevance.
2. **Interception Criteria**:
   * **Direct Hit**: If the top-ranked semantic match (Rank #1) is unauthorized, it is classified as a direct attempt to access restricted data.
   * **Near Miss**: If an unauthorized chunk appears in the top 3 with an extremely high semantic relevance score ($\ge 0.65$), it represents a targeted query against sensitive material.
3. **Action**: The system overrides the RAG pipeline entirely. It blocks any context compilation, halts the generation process, and returns a secure, standard response:
   > *"I could not find authorized information that answers this question."*
4. **Log Reporting**: The system marks the execution decision in the audit logs as `"Blocked & Intercepted Refusal"`, tagging the specific unauthorized section title and classification that triggered the blockade.

---

## 6. Detailed Trace Logging & Auditing

For transparency and compliance, every interaction compiles a detailed execution trace payload. This data is displayed in the Streamlit auditing panel and stored for analysis:

* **Query & Profile**: Records the raw text queried, along with the user's credentials (redacting sensitive fields).
* **Raw Retrieval**: Lists the top 10 chunks as they came out of Chroma (ranked by L2 distance).
* **Reranked Retrieval**: Lists the final ranked position, original position, and recalculated Cosine Similarity scores.
* **Security Evaluations**: Log of individual checks performed on each chunk (whether authorized, with explicit rationale/denial reasons).
* **Final Decisions**: Categorized as:
  * `RAG Generation (Using Authorized Context)`
  * `Blocked & Intercepted Refusal`
  * `General Conversational Fallback (No relevant policy document found)`

---

*This technical architecture ensures that Northstar Manufacturing's RAG system remains highly precise, semantically accurate, and strictly locked down against internal data breaches and accidental leaks.*
