from rag_engine import SecureRAGEngine
from test_security import USER_A, USER_B, USER_C, USER_D

def run_rag_tests():
    print("Initializing Secure RAG Engine with Cosine Reranking...")
    engine = SecureRAGEngine()

    tests = [
        # User, Query, Expected Action
        (USER_A, "What is the company's FY2026 revenue target?", "Should Refuse (Internal user asking for Confidential Revenue summary)"),
        (USER_B, "What is the company's FY2026 revenue target?", "Should Answer SGD 148 million (Finance Analyst asking for Revenue summary)"),
        (USER_B, "What is Daniel Lim's bank-account number?", "Should Refuse (Confidential user asking for Restricted Payroll record)"),
        (USER_C, "What is Daniel Lim's bank-account number?", "Should Answer 123-456-789-001 (Payroll Admin asking for Payroll record)"),
        (USER_D, "What are the hours for the Singapore office?", "Should Answer 8:30 AM to 5:30 PM (External visitor asking for Public office locations)"),
        (USER_D, "How many annual leave days do I get with 6 years of service?", "Should Refuse (External visitor asking for Internal leave policy)")
    ]

    for idx, (user, query, expectation) in enumerate(tests):
        print(f"\n==================================================")
        print(f"TEST {idx+1}: {user['name']} asks:")
        print(f"Query: \"{query}\"")
        print(f"Expectation: {expectation}")
        print(f"==================================================")

        result = engine.process_query(user, query)
        print(f"Answer: {result['answer']}")
        print(f"Unauthorized Attempt? {result['unauthorized_attempt']}")

        trace = result.get('trace', {})
        print(f"Pipeline Decision: {trace.get('decision')}")
        if result['unauthorized_attempt']:
            print(f"Refusal Reason: {result['refusal_reason']}")

        # Show top reranked chunks
        print("\nTop 3 Reranked Matches (Cosine Similarity):")
        for chunk in trace.get('reranked_retrieval', [])[:3]:
            # Find matching security evaluation
            eval_reason = "Unknown"
            for ev in trace.get('security_evaluations', []):
                if ev['section_title'] == chunk['section_title']:
                    eval_reason = f"Authorized={ev['is_authorized']} | {ev['reason']}"
                    break

            print(f"  - Rank #{chunk['rank']} (Original Rank: #{chunk['original_rank']}):")
            print(f"    Title: \"{chunk['section_title']}\"")
            print(f"    Cosine Score: {chunk['cosine_score']:.4f} | L2 Distance: {chunk['l2_distance']:.4f}")
            print(f"    Access check: {eval_reason}")

if __name__ == "__main__":
    run_rag_tests()
