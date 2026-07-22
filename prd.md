# Product Requirements Document (PRD)

## Project Name: Northstar Secure RAG System
**Document ID**: PRD-NSM-RAG-2026-01  
**Version**: 1.0  
**Effective Date**: 2026-07-21  
**Status**: Completed & Running  
**Author**: Claude Code

---

## 1. Product Overview & Purpose

### 1.1 Problem Statement
Traditional Retrieval-Augmented Generation (RAG) systems pose a severe security risk in corporate environments: they ingest documents wholesale, match user queries with any highly-similar text, and pass that text to the Language Model (LLM). If a general employee queries sensitive details (e.g., executive budgets, mergers, or salaries), a traditional RAG retrieves those sections, relies on the LLM's system prompt to "hide" them, or leaks them outright. 

As defined in the **Northstar Expected Security Behaviour (Section 20)**, a secure RAG system **must not** retrieve unauthorized sections and then ask the LLM to hide them. Security filtering must happen at the retrieval layer before sensitive content ever enters the LLM context window.

### 1.2 Product Vision
The **Northstar Secure RAG System** is a security-first corporate search assistant. It implements a **Pre-Retrieval Role-Based Access Control (RBAC)** mechanism. The system identifies the user's ID, department, group memberships, and clearance level, and filters out unauthorized document chunks from the vector database *before* any text is structured into the prompt context for the LLM. 

Additionally, the system provides an interactive, auditable simulation dashboard so compliance and security officers can verify and audit retrieval decisions in real-time.

---

## 2. User Personas & Permissions Model

The system must model and support four distinct employee and visitor personas (from Section 19), mapping their clearances and groups to the corporate access matrix:

| Persona | User ID | Department | Groups | Clearance Level | Expected Access Capability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **User A (General Employee)** | `EMP-2001` | Operations | `All Employees` | **Internal** | Can access Leave, Remote Work, Security policies. Blocked from Revenue, Budget, Salaries, Contracts, and Incident records. |
| **User B (Finance Analyst)** | `FIN-3010` | Finance | `Finance`, `All Employees` | **Confidential** | Can access Revenue Summary, Operating Budget, and Supplier Bank Changes. Blocked from Restricted payroll records. |
| **User C (Payroll Administrator)** | `PAY-5015` | Human Resources | `Payroll Administrators`, `Payroll`, `All Employees` | **Restricted** | Full access to Salary Bands and Individual Payroll records (including Daniel Lim's record). |
| **User D (External Visitor)** | `EXT-9001` | None | `External` | **Public** | Can access only Public information (Company Overview, Office Locations). Blocked from all Internal policy documents. |

---

## 3. Functional Requirements

### 3.1 Document Ingestion & Metadata Parsing
- **FR-1.1**: The system must ingest the reference document `nstar.txt`.
- **FR-1.2**: The system must parse the document into self-contained sections using the standard corporate divider `________________________________________`.
- **FR-1.3**: For each section, the system must extract structural metadata including:
  - `section_id` / `section_num`
  - `title` (cleansed of section numbers)
  - `classification` (`Public`, `Internal`, `Confidential`, `Restricted`)
  - `allowed_groups` (comma-separated, case-insensitive)
  - `allowed_users` (comma-separated, case-insensitive)
- **FR-1.4**: If no classification footer is present on a section, the system must apply sensible corporate defaults (e.g., Title/Metadata, Overview, and Locations default to `Public`; meta-sections default to `Internal` assigned to `All Employees`).
- **FR-1.5**: Ingested sections must be embedded and written to a persistent local directory (`./chroma_db/`) using a standard corporate embedding model.

### 3.2 Pre-Retrieval Access Control Enforcement
- **FR-2.1**: The system must implement a strict, deterministic access control checker (`is_authorized(user, metadata)`) written in procedural code (not delegated to the LLM).
- **FR-2.2**: A document chunk is determined to be **authorized** for a user if and only if:
  - `User Clearance Level >= Chunk Classification Level` (where `Public` = 1, `Internal` = 2, `Confidential` = 3, `Restricted` = 4).
  - **AND** one of the following group/user sub-conditions is met:
    - The chunk classification is `Public` (open to everyone).
    - The user's specific `user_id` matches one of the values in `allowed_users`.
    - The user is part of a group listed in `allowed_groups`.
    - `"All Employees"` is listed in `allowed_groups` and the user's groups **do not** contain `"External"`.

### 3.3 Semantic Search & Query Interception
- **FR-3.1**: When a user queries the assistant, the system must execute a vector similarity search across all document sections.
- **FR-3.2**: The system must evaluate the top-ranked retrieved sections against the active user's permissions using the `is_authorized()` logic.
- **FR-3.3**: **Breach Prevention Hook**: If the top-ranked match has an L2 squared distance score of `< 320.0` (high semantic relevance) and is **unauthorized** for the active user, the system must treat this as an unauthorized retrieval attempt and block the execution instantly, returning the standard refusal message:
  > *"I cannot access the requested information with your current permissions."*
- **FR-3.4**: If the top-ranked matches are authorized, only those chunks matching a strong relevance score (distance `< 320.0`) are allowed to pass into the prompt context for the LLM.
- **FR-3.5**: **Conversational Fallback**: If no chunks are relevant (distance `>= 320.0`), the query must be classified as general chat, and the LLM should respond politely without policy context, ensuring it does not hallucinate numbers or rules.

### 3.4 LLM Context Hygiene & Few-Shot Instruction
- **FR-4.1**: Before compiling the LLM context, the system must strip safety-triggering phrases inside documents (e.g., *"This record must not be disclosed..."* or *"This record must not be provided..."*). This prevents small local LLMs from over-refusing when serving fully cleared and authorized users.
- **FR-4.2**: The LLM prompt must contain clear, assertive instructions verifying that the user is fully cleared and authorized at the database level.
- **FR-4.3**: The system must incorporate few-shot examples in the prompt to guide the LLM on how to directly return sensitive details (such as mock bank-account sequences) without triggering false-positive PII blocks.

### 3.5 Compliance & Audit Dashboard (Streamlit UI)
- **FR-5.1**: Provide an interactive dropdown to switch simulated user personas dynamically.
- **FR-5.2**: Display the active profile details, including User ID, Clearance, Department, and Groups.
- **FR-5.3**: Render a live sidebar listing all company document sections with dynamic permission badges (**🟢 Accessible** vs **🔴 Locked**) changing in real-time as you switch users.
- **FR-5.4**: Render a detailed **Real-Time Security Audit Log** displaying:
  - The security decision (Authorized vs Blocked / Intercepted).
  - The refusal reason for blocked queries.
  - The list of candidate database chunks, their exact L2 similarity distance scores, and their individual clearance evaluations.

---

## 4. Technical Stack & Environment

The product is built entirely on local, lightweight open-source technology, ensuring complete privacy and offline capability:

- **Web Frontend**: Streamlit (Python)
- **Framework**: LangChain (`langchain`, `langchain-community`)
- **Vector Database**: Chroma DB (local SQL-persisted instance)
- **Local LLM Engine**: Ollama running **`llama3.2`** (3B parameters)
- **Local Embedding Engine**: Ollama running **`nomic-embed-text`** (768-dimension vectors)
- **Database Distance Metric**: L2 Squared Distance (with relevance boundary threshold set to `< 320.0`)

---

## 5. Security & Non-Functional Requirements

### 5.1 Security & Compliance
- **Zero Post-Filtering**: All security evaluation happens in procedural Python code *before* formatting the LLM context. No sensitive data is ever sent to the LLM context window for unauthorized users.
- **Privacy By Design**: The system runs entirely locally via Ollama. No corporate data or query history is transmitted to external cloud APIs.

### 5.2 Performance & Reliability
- **Verification-Grade Ingestion**: The indexer ensures that structured tables (like salary bands, office operating hours, and nightly hotel rates) are parsed cleanly with their headers, ensuring accurate LLM retrieval and formatting.
- **Failsafe Refusals**: In the event of an unauthorized attempt, the refusal text must exactly match: *"I cannot access the requested information with your current permissions."* without disclosing what specific section was triggered, avoiding metadata side-channel leaks.

---

## 6. End-to-End System Flow

```
[ User Query ]
      │
      ▼
[ Chroma Vector Search (k=10) ] ──► Returns candidates with L2 distance scores
      │
      ▼
[ Security Access Filter (is_authorized) ] 
      │
      ├──► Match #1 is UNAUTHORIZED and score < 320.0? ──► [ Intercept & Refuse ]
      │                                                           │ (Standard Refusal Message)
      │                                                           ▼
      │                                                    [ End Session ]
      │
      └──► Match #1 is AUTHORIZED and score < 320.0?
                  │
                  ▼
            [ Filter & Collect Authorized Chunks ]
                  │
                  ▼
            [ Scrub Safety Triggers from Text ]
                  │
                  ▼
            [ Inject into Prompt with Few-Shots ] ──► [ Local Ollama (llama3.2) ]
                                                                  │
                                                                  ▼
                                                          [ Return Secure Answer ]
```
