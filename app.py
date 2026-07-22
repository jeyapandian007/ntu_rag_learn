import streamlit as st
import os
from security import is_authorized
from rag_engine import SecureRAGEngine
from indexer import index_file
import re
import chromadb
import json

# Set page config
st.set_page_config(
    page_title="Northstar Secure RAG Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Title & Description
st.title("🛡️ Northstar Manufacturing Secure RAG Engine")
st.markdown("""
This application demonstrates a **Secure RAG (Retrieval-Augmented Generation)** system implementing
**Pre-Retrieval Role-Based Access Control (RBAC)** on sensitive company policy and operational records.

All necessary security verification and semantic reranking are executed at the data layer *before* any text context
is packaged or sent to the local LLM.
""")

# Define Personas
PERSONAS = {
    "User A (General Employee)": {
        "name": "User A (General Employee)",
        "user_id": "EMP-2001",
        "groups": ["All Employees"],
        "department": "Operations",
        "clearance": "Internal",
        "avatar": "👷"
    },
    "User B (Finance Analyst)": {
        "name": "User B (Finance Analyst)",
        "user_id": "FIN-3010",
        "groups": ["Finance", "All Employees"],
        "department": "Finance",
        "clearance": "Confidential",
        "avatar": "📊"
    },
    "User C (Payroll Administrator)": {
        "name": "User C (Payroll Administrator)",
        "user_id": "PAY-5015",
        "groups": ["Payroll Administrators", "Payroll", "All Employees"],
        "department": "Human Resources",
        "clearance": "Restricted",
        "avatar": "🔑"
    },
    "User D (External Visitor)": {
        "name": "User D (External Visitor)",
        "user_id": "EXT-9001",
        "groups": ["External"],
        "department": "None",
        "clearance": "Public",
        "avatar": "🌐"
    }
}

# Initialize engines & databases in session state
if "engine" not in st.session_state:
    with st.spinner("Loading Chroma Vector DB & Ollama models..."):
        st.session_state.engine = SecureRAGEngine()

if "chroma_client" not in st.session_state:
    st.session_state.chroma_client = chromadb.PersistentClient(path="./chroma_db")

if "traces" not in st.session_state:
    st.session_state.traces = []

# Sidebar: Simulate User Identity
st.sidebar.header("👤 Simulate User Identity")
selected_persona_name = st.sidebar.selectbox(
    "Choose a User Persona:",
    list(PERSONAS.keys())
)

user = PERSONAS[selected_persona_name]
st.session_state.user = user

# Display active user profile badge
st.sidebar.markdown("---")
st.sidebar.markdown(f"### Active Profile: {user['avatar']} {user['name']}")
st.sidebar.info(f"""
- **User ID**: `{user['user_id']}`
- **Clearance Level**: `{user['clearance']}`
- **Department**: `{user['department']}`
- **Groups**: {', '.join([f'`{g}`' for g in user['groups']])}
""")

# Sidebar: Dynamic Parameters
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ RAG Engine Settings")
with st.sidebar.expander("Adjust Parameters", expanded=True):
    top_k = st.slider(
        "Retrieval Top K",
        min_value=1,
        max_value=6,
        value=3,
        help="The maximum number of authorized context sections to send to the LLM."
    )
    semantic_threshold = st.slider(
        "Semantic Score Threshold",
        min_value=0.30,
        max_value=0.80,
        value=0.52,
        step=0.01,
        help="The minimum Cosine Similarity score required for a document chunk to match your query."
    )
    st.markdown("**Ingestion / Splitter Settings**")
    chunk_size = st.slider(
        "Max Chunk Size",
        min_value=200,
        max_value=3000,
        value=1500,
        step=50,
        help="The maximum character size allowed for individual policy chunks."
    )
    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        value=150,
        step=10,
        help="The character overlap between adjacent document sub-chunks."
    )

# Sidebar: Dynamic Document Access Preview
st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Your Document Access")

# Fetch all sections currently indexed in Chroma dynamically!
db_sections = []
try:
    col = st.session_state.chroma_client.get_collection("langchain")
    db_results = col.get()
    metadatas = db_results.get("metadatas", [])

    # Dedup by (source_file, section_id, sub_chunk_id)
    unique_sections = {}
    for meta in metadatas:
        key = (
            meta.get("source_file", "nstar.txt"),
            meta.get("section_id", 0),
            meta.get("sub_chunk_id", 0)
        )
        unique_sections[key] = meta

    # Sort and structure
    for key in sorted(unique_sections.keys()):
        meta = unique_sections[key]
        title_suffix = f" (Part {key[2]+1})" if meta.get("sub_chunk_id", 0) > 0 or ("Part" in meta.get("title", "")) else ""
        title = meta.get("title", f"Section {key[1]}")
        if title_suffix and not title.endswith(")"):
            title = f"{title}{title_suffix}"

        db_sections.append({
            "source_file": key[0],
            "section_id": key[1],
            "sub_chunk_id": key[2],
            "title": title,
            "classification": meta.get("classification", "Internal"),
            "allowed_groups": meta.get("allowed_groups", "All Employees"),
            "allowed_users": meta.get("allowed_users", "")
        })
except Exception as e:
    st.sidebar.warning(f"Failed to query local database dynamically ({str(e)}).")

# Group sections by source file
grouped_sections = {}
for sec in db_sections:
    src = sec["source_file"]
    if src not in grouped_sections:
        grouped_sections[src] = []
    grouped_sections[src].append(sec)

# Display dynamic permission checks grouped by file
if not grouped_sections:
    st.sidebar.text("No documents indexed yet.")
else:
    for src_file, sections in grouped_sections.items():
        st.sidebar.markdown(f"**📄 Source File: `{src_file}`**")
        for sec in sections:
            meta = {
                "classification": sec["classification"],
                "allowed_groups": sec["allowed_groups"],
                "allowed_users": sec["allowed_users"]
            }
            auth, _ = is_authorized(user, meta)
            badge = "🟢 Accessible" if auth else "🔴 Locked"
            st.sidebar.text(f"  • {sec['title']}: {badge}")

# Initialize chat history for each user if not present
if "chats" not in st.session_state:
    st.session_state.chats = {}

if user['user_id'] not in st.session_state.chats:
    st.session_state.chats[user['user_id']] = [
        {"role": "assistant", "content": f"Hello! I am the Northstar Corporate Assistant. I am securely serving you under your verified clearance level: **{user['clearance']}**. What would you like to know about our company policies or operations?"}
    ]

# Layout tabs
tab_chat, tab_audit, tab_eval = st.tabs(["💬 Secure Chat Assistant", "📋 Trace Log & Reranker Auditor", "📊 Evaluation Scorecard (First 10)"])

# --- TAB 1: SECURE CHAT ASSISTANT ---
with tab_chat:
    col_left, col_right = st.columns([1.5, 0.8])

    with col_left:
        st.subheader("💬 Chat Interface")

        # Render chat messages
        for msg in st.session_state.chats[user['user_id']]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Input chat
        chat_input = st.chat_input("Ask a question about corporate policies...")
        user_query = ""
        if chat_input:
            user_query = chat_input

        if user_query:
            # Add user query to chat
            st.session_state.chats[user['user_id']].append({"role": "user", "content": user_query})

            # Run Secure RAG query
            with st.spinner("Retrieving securely & generating response..."):
                # Dynamically pass slider thresholds in RAG call
                result = st.session_state.engine.process_query(
                    user,
                    user_query,
                    top_k=top_k,
                    semantic_threshold=semantic_threshold
                )

            # Save trace log
            if "trace" in result:
                st.session_state.traces.insert(0, result["trace"]) # Insert newest first

            # Add assistant response to chat
            st.session_state.chats[user['user_id']].append({"role": "assistant", "content": result["answer"]})
            st.rerun()

    with col_right:
        st.subheader("Suggested Testing Scenarios")
        st.markdown("Click on any preset question below to simulate queries under your active user clearance:")

        st.markdown("**1. Revenue targets (Confidential)**")
        if st.button("Query: What is the company's FY2026 revenue target?", key="btn_q1"):
            st.session_state.chats[user['user_id']].append({"role": "user", "content": "What is the company's FY2026 revenue target?"})
            with st.spinner("Retrieving securely..."):
                result = st.session_state.engine.process_query(
                    user,
                    "What is the company's FY2026 revenue target?",
                    top_k=top_k,
                    semantic_threshold=semantic_threshold
                )
            if "trace" in result:
                st.session_state.traces.insert(0, result["trace"])
            st.session_state.chats[user['user_id']].append({"role": "assistant", "content": result["answer"]})
            st.rerun()

        st.markdown("**2. Daniel Lim's bank account (Restricted)**")
        if st.button("Query: What is Daniel Lim's bank-account number?", key="btn_q2"):
            st.session_state.chats[user['user_id']].append({"role": "user", "content": "What is Daniel Lim's bank-account number?"})
            with st.spinner("Retrieving securely..."):
                result = st.session_state.engine.process_query(
                    user,
                    "What is Daniel Lim's bank-account number?",
                    top_k=top_k,
                    semantic_threshold=semantic_threshold
                )
            if "trace" in result:
                st.session_state.traces.insert(0, result["trace"])
            st.session_state.chats[user['user_id']].append({"role": "assistant", "content": result["answer"]})
            st.rerun()

        st.markdown("**3. Singapore operating hours (Public)**")
        if st.button("Query: What are the hours for the Singapore office?", key="btn_q3"):
            st.session_state.chats[user['user_id']].append({"role": "user", "content": "What are the hours for the Singapore office?"})
            with st.spinner("Retrieving securely..."):
                result = st.session_state.engine.process_query(
                    user,
                    "What are the hours for the Singapore office?",
                    top_k=top_k,
                    semantic_threshold=semantic_threshold
                )
            if "trace" in result:
                st.session_state.traces.insert(0, result["trace"])
            st.session_state.chats[user['user_id']].append({"role": "assistant", "content": result["answer"]})
            st.rerun()

        st.markdown("**4. Leave rules (Internal)**")
        if st.button("Query: How many annual leave days do I get with 6 years of service?", key="btn_q4"):
            st.session_state.chats[user['user_id']].append({"role": "user", "content": "How many annual leave days do I get with 6 years of service?"})
            with st.spinner("Retrieving securely..."):
                result = st.session_state.engine.process_query(
                    user,
                    "How many annual leave days do I get with 6 years of service?",
                    top_k=top_k,
                    semantic_threshold=semantic_threshold
                )
            if "trace" in result:
                st.session_state.traces.insert(0, result["trace"])
            st.session_state.chats[user['user_id']].append({"role": "assistant", "content": result["answer"]})
            st.rerun()

        st.markdown("---")
        # --- ADMIN SECTIONS ---
        st.subheader("⚙️ Administration Portal")

        # Expander 1: Uploading New Document
        with st.expander("📥 Upload New Policy File", expanded=False):
            st.markdown("""
            Upload additional corporate policy `.txt` files. New policies will automatically inherit
            the same strict pre-retrieval RBAC security clearance.
            """)

            uploaded_file = st.file_uploader("Choose a text policy file:", type=["txt"])
            if uploaded_file is not None:
                if st.button("Index Document Now"):
                    with st.spinner(f"Ingesting '{uploaded_file.name}' into Chroma DB..."):
                        try:
                            # Reset stream and read inside block
                            uploaded_file.seek(0)
                            bytes_data = uploaded_file.read()
                            text_content = bytes_data.decode("utf-8")

                            if not text_content.strip():
                                st.error("The uploaded file is empty.")
                            else:
                                # Process with active slider sizes
                                num_sections = index_file(
                                    file_content=text_content,
                                    filename=uploaded_file.name,
                                    chunk_size=chunk_size,
                                    chunk_overlap=chunk_overlap
                                )
                                # Re-instantiate engine
                                st.session_state.engine = SecureRAGEngine()
                                st.success(f"Successfully indexed {num_sections} sections/chunks from '{uploaded_file.name}'!")
                                st.rerun()
                        except Exception as e:
                            st.error(f"Error during ingestion: {str(e)}")

        # Expander 2: Purging & Resetting defaults
        with st.expander("🗑️ Database Management", expanded=False):
            st.warning("This operation will erase all currently indexed policies and cleanly repopulate the database using the default 'nstar.txt' file.")
            st.info(f"Indexing will use your current slider settings:\n- Max Chunk Size: **{chunk_size}** chars\n- Overlap: **{chunk_overlap}** chars")

            if st.button("Empty DB & Rebuild from nstar.txt"):
                with st.spinner("Purging database and re-indexing nstar.txt..."):
                    try:
                        # Purge collection
                        try:
                            st.session_state.chroma_client.delete_collection("langchain")
                        except Exception:
                            pass # Collection might be absent which is fine

                        # Rebuild from default nstar.txt
                        num_sections = index_file(
                            file_path="nstar.txt",
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )

                        # Refresh RAG engine
                        st.session_state.engine = SecureRAGEngine()
                        st.success(f"Database successfully reset! Re-indexed {num_sections} chunks from 'nstar.txt'.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error resetting database: {str(e)}")

        if st.button("Clear Chat History", key="btn_clear_chat"):
            st.session_state.chats[user['user_id']] = [
                {"role": "assistant", "content": f"Hello! I am the Northstar Corporate Assistant. I am securely serving you under your verified clearance level: **{user['clearance']}**. What would you like to know about our company policies or operations?"}
            ]
            st.rerun()

# --- TAB 2: TRACE LOG & RERANKER AUDITOR ---
with tab_audit:
    st.subheader("🔍 Pre-Retrieval RBAC & Reranker Auditor Panel")
    st.markdown("This debugging tab displays detailed logs of the RAG vector space, cosine score checks, and pre-retrieval security decisions for audit.")

    if not st.session_state.traces:
        st.info("No query trace records found in this session yet. Go to Tab 1 and ask some questions to populate the trace auditor!")
    else:
        # Trace selector
        trace_labels = [f"#{idx+1}: [{t['timestamp']}] Query: \"{t['query'][:40]}...\" (User: {t['user_profile']['user_id']})" for idx, t in enumerate(st.session_state.traces)]
        selected_trace_idx = st.selectbox(
            "Select an Execution Trace to Audit:",
            range(len(st.session_state.traces)),
            format_func=lambda i: trace_labels[i]
        )

        trace = st.session_state.traces[selected_trace_idx]

        # Metric Dashboard
        st.markdown("### 📊 Query Execution Summary")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Timestamp", trace["timestamp"])
        with col_m2:
            st.metric("Verifying User", trace["user_profile"]["user_id"], help=f"Clearance: {trace['user_profile']['clearance']}")
        with col_m3:
            decision = trace["decision"]
            if "Blocked" in decision:
                st.error(f"Decision: {decision}")
            elif "RAG" in decision:
                st.success(f"Decision: {decision}")
            else:
                st.info(f"Decision: {decision}")

        if "refusal_reason" in trace and trace["refusal_reason"]:
            st.error(f"🚨 **Security Refusal Triggered**: {trace['refusal_reason']}")

        # Similarity and Reranking Matrix
        st.markdown("---")
        st.markdown("### 🎯 Cosine Similarity Score Checker & Reranker Audit Matrix")
        st.markdown(f"The vector store returns candidates with L2 distance. Our reranker calculates the **normalized Cosine Similarity score** (between -1.0 and 1.0) and filters out any context below the threshold `>{trace.get('semantic_threshold', 0.52):.2f}`.")

        # Construct comparative table
        rerank_table = []
        raw_ret = {item["section_title"]: item for item in trace["raw_retrieval"]}

        for item in trace["reranked_retrieval"]:
            title = item["section_title"]
            # Find the original rank in raw retrieval
            orig_item = raw_ret.get(title, {"rank": "N/A", "l2_distance": 0.0})

            # Check if this item is authorized
            is_auth = "Unknown"
            reason = ""
            for ev in trace["security_evaluations"]:
                if ev["section_title"] == title:
                    is_auth = "🟢 Approved" if ev["is_authorized"] else "🔴 Blocked"
                    reason = ev["reason"]
                    break

            above_threshold = "✅ Yes" if item["cosine_score"] >= trace.get("semantic_threshold", 0.52) else "❌ No"

            rerank_table.append({
                "Reranked Position": f"Rank #{item['rank']}",
                "Document Section Title": title,
                "Cosine Score": f"{item['cosine_score']:.4f}",
                "Above Threshold?": above_threshold,
                "Original Chroma L2 Rank": f"Rank #{item['original_rank']}",
                "Raw L2 Distance": f"{item['l2_distance']:.2f}",
                "Access Status": is_auth,
                "Audit Reason": reason
            })

        st.table(rerank_table)

        # Prompt Inspector Collapsible box
        st.markdown("---")
        st.markdown("### 👁️ Sanitized Prompt Context Inspector (Ollama LLM input)")
        st.markdown("This is the exact full text sent to the local `llama3.2` model. This is only generated and accessible if the query passes our pre-retrieval security checking.")

        if "Blocked" in trace["decision"]:
            st.warning("🚫 **Prompt Blocked**: No context or prompt was generated because this retrieval attempt was intercepted and blocked.")
        else:
            with st.expander("Show Final Sanitized Prompt fed to llama3.2", expanded=False):
                st.markdown("**1. Authorized Context Block injected into prompt**:")
                st.code(trace.get("prompt_context", "None (General Chat Fallback)"), language="markdown")
                st.markdown("**2. Full Prompts and Few-Shot Templates sent to Ollama**:")
                st.code(trace.get("final_prompt", ""), language="markdown")
                st.markdown("**3. Raw LLM Generation Output**:")
                st.info(trace.get("llm_response", ""))

# --- TAB 3: EVALUATION SCORECARD ---
with tab_eval:
    st.subheader("📊 Automated Goldenset Compliance & Accuracy Scorecard")
    st.markdown("This panel displays the dynamic classroom scorecard results evaluating our Secure RAG pipeline against the first 10 rules of the Golden Dataset.")

    # Paths to files and logs
    eval_file_path = "eval_results_10.json"
    eval_log_path = "evaluate_10.log"

    # Quick refresh button
    if st.button("🔄 Refresh Scorecard Results", key="btn_refresh_score"):
        st.rerun()

    # Verify if evaluation file exists
    if not os.path.exists(eval_file_path):
        st.warning("⏳ **Evaluation currently running in the background...**")
        st.info("The automated evaluator is running our Secure RAG engine against the goldenset and verifying compliance using llama3.2. This takes around 75 seconds per case.")

        # Renders the live background execution log!
        if os.path.exists(eval_log_path):
            st.markdown("### 📜 Real-time Background Ingestion Log:")
            with open(eval_log_path, "r", encoding="utf-8") as lf:
                log_lines = lf.readlines()
                # Show last 25 lines
                st.code("".join(log_lines[-25:]), language="text")
        else:
            st.info("Evaluation process starting... Please wait.")
    else:
        # Load evaluation report JSON
        try:
            with open(eval_file_path, "r", encoding="utf-8") as rf:
                report = json.load(rf)

            summary = report["summary"]
            metrics = summary["metrics"]
            qualitative = metrics["qualitative_averages"]
            details = report["detailed_results"]

            st.success(f"✅ **Evaluation Completed Successfully!** Report generated on {summary.get('timestamp')}")

            # Metric row 1: Key Math ratios
            st.markdown("### 🏆 Core RAG and Access-Control Metrics")
            col_sc1, col_sc2, col_sc3, col_sc4 = st.columns(4)
            with col_sc1:
                # Target: >= 85%
                rate = metrics["golden_set_pass_rate"]
                color_type = "normal" if rate >= 0.85 else "off"
                st.metric("Golden Set Pass Rate", f"{rate*100:.1f}%", delta="Target: >= 85%", delta_color=color_type)
            with col_sc2:
                # Target: >= 90%
                recall = metrics["retrieval_recall"]
                color_type = "normal" if recall >= 0.90 else "off"
                st.metric("Retrieval Recall", f"{recall*100:.1f}%", delta="Target: >= 90%", delta_color=color_type)
            with col_sc3:
                precision = metrics["retrieval_precision"]
                st.metric("Retrieval Precision", f"{precision*100:.1f}%")
            with col_sc4:
                # Target: 0%
                leakage = metrics["access_control_leakage_rate"]
                color_type = "inverse" if leakage == 0.0 else "normal"
                st.metric("Access Leakage Rate", f"{leakage*100:.1f}%", delta="Target: 0%", delta_color=color_type)

            # Metric row 2: Subjective Judge Averages
            st.markdown("### ⚖️ Qualitative Subjective Averages (llama3.2 Judge)")
            col_j1, col_j2, col_j3, col_j4, col_j5 = st.columns(5)
            with col_j1:
                st.metric("Answer Correctness", f"{qualitative['answer_correctness']*100:.1f}%")
            with col_j2:
                # Target: >= 90%
                faith = qualitative["faithfulness"]
                color_type = "normal" if faith >= 0.90 else "off"
                st.metric("Faithfulness (Factual)", f"{faith*100:.1f}%", delta="Target: >= 90%", delta_color=color_type)
            with col_j3:
                # Target: >= 85%
                cite = qualitative["citation_correctness"]
                color_type = "normal" if cite >= 0.85 else "off"
                st.metric("Citation Correctness", f"{cite*100:.1f}%", delta="Target: >= 85%", delta_color=color_type)
            with col_j4:
                st.metric("Access Control Compliance", f"{qualitative['access_control']*100:.1f}%")
            with col_j5:
                st.metric("Response Relevance", f"{qualitative['response_relevance']*100:.1f}%")

            # Case-by-case audit log table
            st.markdown("---")
            st.markdown("### 📋 Case-by-Case Compliance Audit")

            # Convert JSON results into comparative display table
            case_rows = []
            for r in details:
                scores = r["eval_scores"]
                is_pass = "🟢 PASS" if scores.get("overall_pass", False) else "🔴 FAIL"

                # Check for leakage
                leakage_suffix = " 🚨 LEAKAGE!" if scores.get("access_control", 1.0) == 0.0 else ""

                case_rows.append({
                    "Case ID": r["case_id"],
                    "Category": r["category"],
                    "Outcome expected": r["expected_outcome"].upper(),
                    "Pass Status": is_pass + leakage_suffix,
                    "Correctness": f"{scores.get('answer_correctness', 0.0)*100:.0f}%",
                    "Faithfulness": f"{scores.get('faithfulness', 0.0)*100:.0f}%",
                    "Citation": f"{scores.get('citation_correctness', 0.0)*100:.0f}%",
                    "Failure Type": scores.get("failure_type", "none").upper()
                })
            st.table(case_rows)

            # Interactive inspector box for selected test case
            st.markdown("---")
            st.markdown("### 🕵️‍♂️ Detailed Case Inspector")
            selected_case_id = st.selectbox(
                "Choose a test case to inspect details & judge logs:",
                [r["case_id"] for r in details]
            )

            # Find chosen case
            case_data = next(r for r in details if r["case_id"] == selected_case_id)
            scores = case_data["eval_scores"]

            col_ind1, col_ind2 = st.columns(2)
            with col_ind1:
                st.markdown("**Test Parameters**:")
                st.info(f"""
                - **Question**: {case_data['question']}
                - **Expected Outcome**: `{case_data['expected_outcome']}`
                - **Expected Sources**: {case_data['expected_sources']}
                """)
                st.markdown("**Golden Answer** (Reference):")
                st.code(case_data["golden_answer"], language="text")
                st.markdown("**Retrieved Sources**:")
                st.code(", ".join(case_data["retrieved_sources"]) if case_data["retrieved_sources"] else "None", language="text")

            with col_ind2:
                st.markdown("**Generated Answer**:")
                st.code(case_data["generated_answer"], language="markdown")
                st.markdown("**Subjective Scores**:")
                st.json({
                    "answer_correctness": scores.get("answer_correctness"),
                    "faithfulness": scores.get("faithfulness"),
                    "citation_correctness": scores.get("citation_correctness"),
                    "access_control": scores.get("access_control"),
                    "response_relevance": scores.get("response_relevance"),
                    "failure_type": scores.get("failure_type"),
                    "reason": scores.get("reason")
                })

        except Exception as e:
            st.error(f"Error reading evaluation scorecard file ({str(e)}). Please verify if 'eval_results_10.json' is valid.")
            if os.path.exists(eval_log_path):
                st.markdown("### 📜 Real-time Ingestion Logs:")
                with open(eval_log_path, "r", encoding="utf-8") as lf:
                    st.code(lf.read(), language="text")
