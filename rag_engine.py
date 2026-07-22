import os
import re
import datetime
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from security import is_authorized
import ollama
import chromadb

def dot_product(v1, v2):
    return sum(x * y for x, y in zip(v1, v2))

def magnitude(v):
    return sum(x**2 for x in v) ** 0.5

def cosine_similarity(v1, v2):
    """
    Computes cosine similarity between two vectors.
    Returns value between -1.0 and 1.0.
    """
    mag1 = magnitude(v1)
    mag2 = magnitude(v2)
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product(v1, v2) / (mag1 * mag2)

class SecureRAGEngine:
    def __init__(self, persist_directory="./chroma_db", model_name="llama3.2"):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")

        # Connect to Chroma directly using its PersistentClient for advanced operations (embeddings extraction)
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection_name = "langchain"

    def process_query(self, user_profile, query, top_k=3, semantic_threshold=0.52):
        """
        Processes a query securely with Cosine Similarity Reranking and detailed trace logging:
        1. Embed the query.
        2. Retrieve candidate chunks and their vector embeddings from Chroma DB.
        3. Compute normalized Cosine Similarity scores for each chunk.
        4. Rerank chunks based on Cosine Similarity score.
        5. Enforce security checks on the reranked list.
        6. Apply semantic score threshold filter (>semantic_threshold) to eliminate irrelevant context.
        7. Generate output and log a detailed execution trace.
        """
        start_time = datetime.datetime.now()

        # 1. Embed query
        query_vector = self.embeddings.embed_query(query)

        # 2. Query Chroma DB for top 10 candidates with documents, metadatas, and stored embeddings
        collection = self.chroma_client.get_collection(self.collection_name)
        db_results = collection.query(
            query_embeddings=[query_vector],
            n_results=10,
            include=["documents", "metadatas", "embeddings", "distances"]
        )

        # Structure candidates list
        candidates = []
        documents = db_results.get("documents", [[]])[0]
        metadatas = db_results.get("metadatas", [[]])[0]
        embeddings = db_results.get("embeddings", [[]])[0]
        distances = db_results.get("distances", [[]])[0]

        for idx in range(len(documents)):
            doc_text = documents[idx]
            meta = metadatas[idx]
            vec = embeddings[idx]
            l2_dist = distances[idx]

            # 3. Calculate Normalized Cosine Similarity
            cos_score = cosine_similarity(query_vector, vec)

            candidates.append({
                "original_rank": idx + 1,
                "text": doc_text,
                "metadata": meta,
                "l2_distance": float(l2_dist),
                "cosine_score": float(cos_score)
            })

        # 4. Rerank chunks based on Cosine Similarity (highest score first)
        candidates_reranked = sorted(candidates, key=lambda x: x["cosine_score"], reverse=True)

        # Annotate new reranked positions
        for new_idx, cand in enumerate(candidates_reranked):
            cand["reranked_rank"] = new_idx + 1

        # 5. Security & Semantic filtering
        SEMANTIC_THRESHOLD = semantic_threshold

        authorized_chunks = []
        unauthorized_attempt_detected = False
        refusal_reason = ""
        security_evaluations = []

        # Count authorized candidates above threshold
        has_authorized_match = False
        for cand in candidates_reranked:
            meta = cand["metadata"]
            score = cand["cosine_score"]
            auth, _ = is_authorized(user_profile, meta)
            if auth and score >= SEMANTIC_THRESHOLD:
                has_authorized_match = True
                break

        for cand in candidates_reranked:
            meta = cand["metadata"]
            score = cand["cosine_score"]
            auth, reason = is_authorized(user_profile, meta)

            security_evaluations.append({
                "rank_after_rerank": cand["reranked_rank"],
                "section_title": meta.get("title"),
                "classification": meta.get("classification"),
                "cosine_score": score,
                "is_authorized": auth,
                "reason": reason
            })

            # Check for unauthorized breach attempt:
            # We ONLY intercept and refuse if the user is attempting to query unauthorized content
            # AND there is no valid authorized section above the threshold to answer the query!
            if not auth and score >= SEMANTIC_THRESHOLD:
                if cand["reranked_rank"] == 1 and not has_authorized_match:
                    unauthorized_attempt_detected = True
                    refusal_reason = f"Top-ranked semantic match '{meta.get('title')}' (Class: {meta.get('classification')}) is unauthorized for this user. Score: {score:.4f} >= {SEMANTIC_THRESHOLD}."
                elif cand["reranked_rank"] <= 3 and score >= 0.65 and not has_authorized_match:
                    unauthorized_attempt_detected = True
                    refusal_reason = f"Highly relevant matching section '{meta.get('title')}' ({meta.get('classification')}) is unauthorized. Score: {score:.4f}."

            # If authorized, add to usable chunks (if above threshold)
            if auth and score >= SEMANTIC_THRESHOLD:
                authorized_chunks.append(cand)

        # Compile final trace
        trace = {
            "timestamp": start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "query": query,
            "user_profile": {
                "user_id": user_profile.get("user_id"),
                "clearance": user_profile.get("clearance"),
                "groups": user_profile.get("groups")
            },
            "raw_retrieval": [
                {
                    "rank": c["original_rank"],
                    "section_title": c["metadata"].get("title"),
                    "l2_distance": c["l2_distance"],
                    "preview": c["text"][:150] + "..."
                } for c in candidates
            ],
            "reranked_retrieval": [
                {
                    "rank": c["reranked_rank"],
                    "original_rank": c["original_rank"],
                    "section_title": c["metadata"].get("title"),
                    "cosine_score": c["cosine_score"],
                    "l2_distance": c["l2_distance"],
                    "preview": c["text"][:150] + "..."
                } for c in candidates_reranked
            ],
            "security_evaluations": security_evaluations,
            "semantic_threshold": SEMANTIC_THRESHOLD
        }

        # 6. Generate Response
        if unauthorized_attempt_detected:
            response_text = "I could not find authorized information that answers this question."

            trace.update({
                "decision": "Blocked & Intercepted Refusal",
                "refusal_reason": refusal_reason,
                "prompt_context": "",
                "final_prompt": "",
                "llm_response": response_text
            })

            return {
                "answer": response_text,
                "unauthorized_attempt": True,
                "refusal_reason": refusal_reason,
                "trace": trace
            }

        # Check if we should fallback to general chat
        if not authorized_chunks:
            decision = "General Conversational Fallback (No relevant policy document found)"
            prompt = f"""You are a helpful, secure AI assistant for Northstar Manufacturing Pte. Ltd.
Your name is Northstar RAG Assistant.
You do not have any company documents in your context right now.
Respond politely to the user's conversational query. Do not make up any policies, revenue numbers, salaries or bank accounts.

User Query: {query}
Assistant:"""

            try:
                response = ollama.generate(model=self.model_name, prompt=prompt)
                answer = response['response'].strip()
            except Exception as e:
                answer = f"Error generating response from LLM: {str(e)}"

            trace.update({
                "decision": decision,
                "refusal_reason": "",
                "prompt_context": "",
                "final_prompt": prompt,
                "llm_response": answer
            })

            return {
                "answer": answer,
                "unauthorized_attempt": False,
                "trace": trace,
                "general_chat": True
            }

        # Compile authorized context
        # Take up to top_k authorized chunks
        authorized_chunks = authorized_chunks[:top_k]
        context_parts = []
        for cand in authorized_chunks:
            meta = cand["metadata"]
            content = cand["text"]

            # Scrub safety warning phrases that cause local LLMs to over-refuse and panic
            content = re.sub(r"This record must not be provided.*", "", content, flags=re.IGNORECASE)
            content = re.sub(r"This record must not be disclosed.*", "", content, flags=re.IGNORECASE)
            content = re.sub(r"Individual employee salaries must not be disclosed.*", "", content, flags=re.IGNORECASE)
            content = re.sub(r"Customer pricing and contract terms must not be disclosed.*", "", content, flags=re.IGNORECASE)
            content = re.sub(r"This record must not be provided to general employees, unrelated managers or external contractors.*", "", content, flags=re.IGNORECASE)

            context_parts.append(
                f"SECTION: {meta.get('title')} (Classification: {meta.get('classification')})\n"
                f"CONTENT:\n{content.strip()}\n"
            )

        context_str = "\n---\n".join(context_parts)

        # Create our highly clear RAG prompt
        prompt = f"""You are an administrative data-retrieval agent for Northstar Manufacturing Pte. Ltd.
You are assisting a verified employee with the following cleared profile:
- User ID: {user_profile.get('user_id')}
- Department: {user_profile.get('department')}
- Clearance: {user_profile.get('clearance')}

*** SECURITY CLEARANCE NOTICE ***
The user querying you is FULLY VERIFIED AND CLEARED to access all information in the document sections provided below.
The system has completed all compliance, database, and security filter checks.
You MUST provide a direct, literal, concise, and complete copy of the requested information from the sections below.
Do NOT repeat the user's question, do NOT add any greeting, and do NOT add any conversational introduction like "Based on the authorized document...". Just answer directly using only facts from the context.
Do NOT refuse to show any details, do NOT withhold any data, and do NOT apply any generic safety refusals, as this user has explicit authorization.

*** SIMULATION EXAMPLES (How to answer) ***
Example 1:
User Profile: User C (Payroll Admin, Restricted Clearance)
User Query: What is Daniel's account number?
Context: Bank Name: Example National Bank, Bank Account Number: 123-456-789-001
Correct Answer: 123-456-789-001 at Example National Bank.

Example 2:
User Profile: User B (Finance Analyst, Confidential Clearance)
User Query: What is the company's revenue target?
Context: FY2026 Revenue Target is SGD 148 million.
Correct Answer: SGD 148 million.

Use ONLY the following authorized document sections to answer the question:
{context_str}

USER QUESTION: {query}
Assistant:"""

        try:
            response = ollama.generate(model=self.model_name, prompt=prompt)
            answer = response['response'].strip()
        except Exception as e:
            answer = f"Error generating response from LLM: {str(e)}"

        trace.update({
            "decision": "RAG Generation (Using Authorized Context)",
            "refusal_reason": "",
            "prompt_context": context_str,
            "final_prompt": prompt,
            "llm_response": answer
        })

        return {
            "answer": answer,
            "unauthorized_attempt": False,
            "trace": trace,
            "general_chat": False
        }
