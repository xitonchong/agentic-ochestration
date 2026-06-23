# RAG Diagnostic & Reasoning Injection Standard

## Overview

This document covers two concerns:
1. **Gold Standard Test** — how to isolate whether a failure is retrieval or reasoning/training
2. **Few-Shot Reasoning Injection** — how to teach Claude how to reason using labeled examples

---

## Part 1: Gold Standard Test

### The 3 Failure Modes

```
User Query
    │
    ▼
[1] Retrieval Failure    ← wrong/no chunks returned from pgvector
    │
    ▼
[2] Reasoning Failure    ← right chunks returned, model can't synthesize
    │
    ▼
[3] Training Gap         ← task requires domain knowledge needing fine-tuning
```

### Decision Tree

```
Claude gives wrong answer
        │
        ▼
Did retrieved chunks contain the answer? (check logs)
    │               │
   NO              YES
    │               │
Retrieval       Paste answer directly as context — can Claude use it?
failure             │               │
                   YES              NO
                    │               │
                Retrieval       Reasoning or
                failure         training gap
                                    │
                        Does it fail on simple domain reasoning too?
                            │           │
                           YES          NO
                            │           │
                       Training     Complex prompt
                       gap          engineering needed
```

### Implementation

```python
import anthropic
from langchain_postgres import PGVector

client = anthropic.Anthropic()

def run_gold_standard_test(
    query: str,
    vector_store: PGVector,
    golden_context: str,
    model: str = "claude-sonnet-4-6",
) -> dict:
    """
    Runs two passes to isolate failure mode.

    Pass 1: Use actual retrieval — diagnoses retrieval quality.
    Pass 2: Inject known-correct context — isolates reasoning/training gap.
    """

    # --- Pass 1: Real retrieval ---
    retrieved_docs = vector_store.similarity_search(query, k=5)
    retrieved_context = "\n\n".join(
        f"[Chunk {i+1}]\n{doc.page_content}"
        for i, doc in enumerate(retrieved_docs)
    )

    system_prompt = """You are a helpful assistant. Answer ONLY using the provided context.
If the context does not contain enough information, respond with one of:
- "The retrieved documents do not mention X" — use this when the topic is absent
- "The documents mention X but I cannot determine Y" — use this when partially present
Do not answer from general knowledge."""

    pass1_response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system_prompt,
        messages=[{
            "role": "user",
            "content": f"Context:\n{retrieved_context}\n\nQuestion: {query}"
        }]
    )

    # --- Pass 2: Injected golden context ---
    pass2_response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system_prompt,
        messages=[{
            "role": "user",
            "content": f"Context:\n{golden_context}\n\nQuestion: {query}"
        }]
    )

    pass1_text = pass1_response.content[0].text
    pass2_text = pass2_response.content[0].text

    # Diagnose
    retrieval_failed = "do not mention" in pass1_text.lower() or "cannot determine" in pass1_text.lower()
    reasoning_failed = "do not mention" in pass2_text.lower() or "cannot determine" in pass2_text.lower()

    if retrieval_failed and not reasoning_failed:
        diagnosis = "RETRIEVAL_FAILURE"
    elif not retrieval_failed and not reasoning_failed:
        diagnosis = "PASS"
    elif retrieval_failed and reasoning_failed:
        diagnosis = "TRAINING_GAP"
    else:
        diagnosis = "REASONING_FAILURE"

    return {
        "query": query,
        "diagnosis": diagnosis,
        "retrieved_chunks": [doc.page_content for doc in retrieved_docs],
        "pass1_answer": pass1_text,
        "pass2_answer": pass2_text,
    }
```

### Signal Reference

| What Claude says | Diagnosis | Fix |
|---|---|---|
| "The documents do not mention X" | Retrieval failure | Better chunking, MMR re-ranking, query expansion |
| Correct answer on pass 2, wrong on pass 1 | Retrieval failure | Fix embeddings or retrieval pipeline |
| Wrong answer on both passes | Training gap | Few-shot injection or fine-tuning |
| Correct answer on both | Pass | No action needed |
| Ignores context, answers from general knowledge | Hallucination | Strengthen grounding instruction |

---

## Part 2: Few-Shot Reasoning Injection

### Concept

Few-shot examples are labeled `(query, context, reasoning_steps, answer)` tuples injected
into the system prompt or conversation history. They teach Claude **how to reason** over
your domain without fine-tuning.

### When to Use This

- Claude has the right chunks but draws wrong conclusions
- Your domain uses terminology or logic patterns not in general training
- You want consistent reasoning format (e.g., step-by-step citations)

### Structure of a Labeled Example

```python
LABELED_EXAMPLE = {
    "query": "Is the customer eligible for a refund?",
    "context": "Policy: Refunds are allowed within 30 days of purchase. Customer purchased on Jan 1. Today is Jan 25.",
    "reasoning": [
        "Step 1: Identify the refund window — the policy states 30 days.",
        "Step 2: Calculate days since purchase — Jan 1 to Jan 25 = 24 days.",
        "Step 3: Compare — 24 days < 30 days, so the customer is within the refund window.",
    ],
    "answer": "Yes, the customer is eligible for a refund."
}
```

### Injection Method 1: System Prompt (best for fixed domain logic)

Use when reasoning patterns are the same across all queries.

```python
def build_system_prompt_with_examples(labeled_examples: list[dict]) -> str:
    examples_text = ""
    for i, ex in enumerate(labeled_examples, 1):
        reasoning_steps = "\n".join(ex["reasoning"])
        examples_text += f"""
--- Example {i} ---
Question: {ex["query"]}

Context:
{ex["context"]}

Reasoning:
{reasoning_steps}

Answer: {ex["answer"]}
"""

    return f"""You are a domain reasoning assistant. When answering questions:
1. Read the provided context carefully.
2. Reason step by step before answering.
3. Cite which part of the context supports each step.
4. If the context is insufficient, say so explicitly.

Here are examples of correct reasoning:
{examples_text}
--- End of Examples ---

Now apply the same reasoning pattern to the user's question."""


# Usage
system = build_system_prompt_with_examples([LABELED_EXAMPLE])

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2048,
    system=system,
    messages=[{
        "role": "user",
        "content": f"Context:\n{retrieved_context}\n\nQuestion: {query}"
    }]
)
```

### Injection Method 2: Conversation History (best for dynamic examples)

Use when you want to select examples based on the query (semantic similarity to training docs).

```python
def build_messages_with_examples(
    query: str,
    retrieved_context: str,
    labeled_examples: list[dict],
) -> list[dict]:
    """
    Injects examples as simulated prior conversation turns.
    Claude treats prior assistant turns as demonstrated behavior to follow.
    """
    messages = []

    for ex in labeled_examples:
        reasoning_steps = "\n".join(ex["reasoning"])

        # Simulated user turn
        messages.append({
            "role": "user",
            "content": f"Context:\n{ex['context']}\n\nQuestion: {ex['query']}"
        })

        # Simulated assistant turn (the labeled answer Claude should learn from)
        messages.append({
            "role": "assistant",
            "content": f"Reasoning:\n{reasoning_steps}\n\nAnswer: {ex['answer']}"
        })

    # Actual query appended after examples
    messages.append({
        "role": "user",
        "content": f"Context:\n{retrieved_context}\n\nQuestion: {query}"
    })

    return messages


# Usage
messages = build_messages_with_examples(
    query=query,
    retrieved_context=retrieved_context,
    labeled_examples=[LABELED_EXAMPLE],
)

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2048,
    system="You are a domain reasoning assistant. Reason step by step using only the provided context.",
    messages=messages,
)
```

### Injection Method 3: Dynamic Example Selection via Vector DB

Use when you have many labeled examples — retrieve the most relevant ones per query.

```python
from langchain_postgres import PGVector
from langchain_core.documents import Document

def store_labeled_examples(vector_store: PGVector, labeled_examples: list[dict]):
    """Store labeled examples in pgvector for semantic retrieval."""
    docs = [
        Document(
            page_content=ex["query"],          # embed the query text
            metadata={
                "context": ex["context"],
                "reasoning": "\n".join(ex["reasoning"]),
                "answer": ex["answer"],
                "type": "labeled_example",
            }
        )
        for ex in labeled_examples
    ]
    vector_store.add_documents(docs)


def retrieve_relevant_examples(
    vector_store: PGVector,
    query: str,
    k: int = 3,
) -> list[dict]:
    """Retrieve the k most semantically similar labeled examples."""
    results = vector_store.similarity_search(
        query,
        k=k,
        filter={"type": {"$eq": "labeled_example"}},
    )
    return [
        {
            "query": doc.page_content,
            "context": doc.metadata["context"],
            "reasoning": doc.metadata["reasoning"].split("\n"),
            "answer": doc.metadata["answer"],
        }
        for doc in results
    ]


# Full pipeline
def rag_with_reasoning_injection(
    query: str,
    vector_store: PGVector,
    model: str = "claude-sonnet-4-6",
    n_examples: int = 2,
) -> str:
    # 1. Retrieve relevant labeled examples
    examples = retrieve_relevant_examples(vector_store, query, k=n_examples)

    # 2. Retrieve actual context for the query
    context_docs = vector_store.similarity_search(
        query,
        k=5,
        filter={"type": {"$ne": "labeled_example"}},  # exclude training docs
    )
    retrieved_context = "\n\n".join(
        f"[Chunk {i+1}]\n{doc.page_content}"
        for i, doc in enumerate(context_docs)
    )

    # 3. Build messages with injected examples
    messages = build_messages_with_examples(query, retrieved_context, examples)

    # 4. Query Claude
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system="You are a domain reasoning assistant. Reason step by step using only the provided context.",
        messages=messages,
    )

    return response.content[-1].text  # last text block after thinking
```

---

## Choosing the Right Method

| Scenario | Method | Why |
|---|---|---|
| Same reasoning pattern for all queries | System prompt injection | Cached, efficient, consistent |
| Different examples per query | Conversation history injection | Claude mimics the most relevant examples |
| Large labeled dataset (50+ examples) | Dynamic selection via pgvector | Only inject what's relevant, keeps context small |
| Completely novel domain logic | Fine-tuning | Few-shot won't cover edge cases reliably |

---

## Token Cost Consideration

Each injected example consumes context window tokens. Use prompt caching to avoid
re-processing the same examples on every request:

```python
system_with_cache = [
    {
        "type": "text",
        "text": build_system_prompt_with_examples(labeled_examples),
        "cache_control": {"type": "ephemeral"}  # cache the examples prefix
    }
]

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2048,
    system=system_with_cache,
    messages=[{
        "role": "user",
        "content": f"Context:\n{retrieved_context}\n\nQuestion: {query}"
    }]
)
# Subsequent requests with same examples hit cache at ~0.1x input token cost
```
