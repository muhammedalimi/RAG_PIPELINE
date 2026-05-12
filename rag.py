"""
Exercise 3: RAG Pipeline with Gemini Embeddings
Name: Muhammed Alimi
Course: AI for People

This script includes:
Part A: Document processing and embedding
Part B: Retrieval implementation with test results
Part C: RAG generation with example outputs
Part D: RAGAS-style evaluation for 10 test questions
"""

from google import genai
from google.genai import errors
import numpy as np
import pandas as pd
import time
import re

# =========================
# SET UP CLIENT
# =========================


client = genai.Client(api_key="Your API Key Here")



# =========================
# PART A: DOCUMENT PROCESSING AND EMBEDDING
# =========================

documents = [

    """Context design determines how effective an AI system is in real use. Systems with poor context frustrate users, while those with strong context can integrate memory, retrieval, and tool usage seamlessly. Effective AI systems retrieve relevant information, maintain conversational memory, and execute actions while aligning with user needs and expectations.""",

    """Conversational AI systems often struggle with long-term memory and accessing current information. These limitations motivate techniques such as function calling, retrieval-augmented generation (RAG), and structured memory systems to improve performance and reliability.""",

    """AI systems accessed through APIs operate as function calls rather than chat interfaces. Each call is independent unless developers explicitly manage context. This requires careful handling of memory, system instructions, and retrieved information to maintain continuity across interactions.""",

    """System prompts define how an AI behaves across interactions. They encode rules such as tone, structure, and constraints. Well-designed system prompts act as invisible policies that guide responses consistently without requiring users to restate instructions each time.""",

    """Context design involves balancing too little and too much information. Insufficient context leads to generic responses, while excessive context overwhelms the model or exceeds token limits. Poor structure can cause the model to ignore important details, known as the lost-in-the-middle problem.""",

    """Retrieval-Augmented Generation (RAG) improves AI accuracy by retrieving relevant documents before generating a response. This allows the model to ground answers in real data rather than relying only on training knowledge, reducing hallucinations and improving trustworthiness.""",

    """The RAG pipeline consists of chunking documents, embedding them into vector representations, retrieving relevant chunks using similarity search, and generating responses based on the retrieved context. This process enables AI systems to provide more accurate and up-to-date information.""",

    """Embeddings represent text as numerical vectors in a semantic space. Similar texts are located close together in this space. At query time, the system embeds the query and retrieves the most similar document chunks using cosine similarity.""",

    """RAG systems can fail if retrieval does not return relevant documents or if the model ignores retrieved context. Well-designed systems acknowledge when they lack sufficient information instead of generating incorrect answers.""",

    """Hybrid search combines keyword-based retrieval with semantic vector search. This improves performance by capturing both exact matches and conceptual similarity, especially in technical domains where precise terminology matters.""",

    """Reranking improves retrieval quality by selecting the most relevant documents from an initial set of candidates. This ensures that only the most useful context is passed to the language model, improving both efficiency and accuracy.""",

    """Query decomposition breaks complex questions into smaller sub-questions. Each sub-question is processed independently, and the results are combined to produce a more accurate and comprehensive answer.""",

    """Agentic RAG allows AI systems to perform multiple retrieval steps iteratively. The system retrieves information, evaluates gaps, and retrieves additional context as needed before generating a final response.""",

    """The RAGAS framework evaluates RAG systems using four metrics: faithfulness, answer relevance, context relevance, and context recall. These metrics help assess whether responses are accurate, relevant, and grounded in retrieved information.""",

    """Faithfulness measures whether the generated answer is supported by the retrieved context. Answer relevance evaluates whether the response addresses the user’s question. Context relevance and recall assess the quality of retrieved documents.""",

    """Common RAG failure modes include lost-in-the-middle effects, context conflation, citation hallucination, and retrieval cascade failures. These issues can reduce system reliability if not properly managed.""",

    """Good RAG systems explicitly communicate uncertainty. When relevant information is not found, the system should acknowledge limitations instead of generating plausible but incorrect responses.""",

    """RAG systems can improve accuracy but also introduce overreliance risks. Users may trust AI-generated summaries without reviewing original sources, leading to shallow understanding and potential mistakes in critical decisions.""",

    """Trust calibration ensures users rely on AI appropriately. Systems should communicate confidence levels clearly, helping users decide when to trust, verify, or seek additional information.""",

    """Human-centered AI design balances efficiency with user understanding. While RAG enables faster information retrieval, it should also encourage users to engage with source material when decisions are important."""
]


def chunk_document(text, chunk_size=300, overlap=50):
    """Split document into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def embed_chunks(chunks):
    """Generate embeddings for all chunks."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks
    )
    return np.array([e.values for e in result.embeddings])


all_chunks = []
chunk_sources = []

for i, doc in enumerate(documents):
    chunks = chunk_document(doc, chunk_size=300, overlap=50)
    all_chunks.extend(chunks)
    chunk_sources.extend([i] * len(chunks))

embeddings = embed_chunks(all_chunks)

print("Total documents:", len(documents))
print("Total chunks:", len(all_chunks))
print("Embeddings shape:", embeddings.shape)
print("First embedding first 10 values:", embeddings[0][:10])


# =========================
# PART B: RETRIEVAL IMPLEMENTATION
# =========================

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(query, embeddings, chunks, top_k=3):
    """Retrieve top-k most similar chunks for a query."""
    query_result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query]
    )
    query_embedding = np.array(query_result.embeddings[0].values)

    similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    return [(chunks[i], similarities[i]) for i in top_indices]


test_queries = [
    "What is RAG?",
    "What are embeddings?",
    "What is faithfulness in RAG evaluation?",
    "Why do RAG systems reduce hallucinations?",
    "What is hybrid search?"
]

for q in test_queries:
    print("\nQuery:", q)
    results = retrieve(q, embeddings, all_chunks, top_k=3)
    for i, (chunk, score) in enumerate(results, 1):
        print(f"\nResult {i} | Score: {score:.4f}")
        print(chunk)


# =========================
# PART C: RAG GENERATION
# =========================

def rag_generate(query, embeddings, chunks, top_k=3):
    """Generate response using retrieved context."""
    retrieved = retrieve(query, embeddings, chunks, top_k=top_k)

    context = "\n\n".join(
        [f"[Source {i+1}] {chunk}" for i, (chunk, score) in enumerate(retrieved)]
    )

    prompt = f"""
Answer the question based only on the provided context.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {query}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return {
        "query": query,
        "retrieved_chunks": retrieved,
        "context": context,
        "answer": response.text.strip()
    }


example_queries = [
    "What is Retrieval-Augmented Generation?",
    "What are embeddings?",
    "What is faithfulness in RAG evaluation?"
]

for q in example_queries:
    result = rag_generate(q, embeddings, all_chunks, top_k=3)
    print("\n" + "=" * 60)
    print("Query:", result["query"])
    print("\nAnswer:")
    print(result["answer"])


# =========================
# PART D: RAGAS-STYLE EVALUATION
# =========================

test_questions_d = [
    "What is Retrieval-Augmented Generation?",
    "Why does RAG reduce hallucinations?",
    "What are embeddings?",
    "How does cosine similarity help retrieval?",
    "What is hybrid search?",
    "What is reranking in RAG?",
    "What is query decomposition?",
    "What is faithfulness in RAG evaluation?",
    "What is context recall in RAGAS?",
    "Why should RAG systems communicate uncertainty?"
]

reference_answers = [
    "Retrieval-Augmented Generation improves AI responses by retrieving relevant documents before generation and grounding answers in retrieved context.",
    "RAG reduces hallucinations by grounding responses in retrieved external documents instead of relying only on model training knowledge.",
    "Embeddings are numerical vector representations of text that place semantically similar content close together in vector space.",
    "Cosine similarity compares query and document embeddings to find the most semantically similar chunks.",
    "Hybrid search combines keyword search and semantic vector search to improve retrieval quality.",
    "Reranking reorders retrieved candidate documents so the most relevant chunks are passed to the model.",
    "Query decomposition breaks complex questions into smaller sub-questions and retrieves information for each part.",
    "Faithfulness measures whether the generated answer is supported by the retrieved context.",
    "Context recall measures whether retrieval found all the relevant information needed to answer the question.",
    "RAG systems should communicate uncertainty so they avoid confident but unsupported answers when retrieval is weak."
]


def evaluate_ragas_all_in_one(query, answer, context, reference_answer="", max_retries=5):
    """Evaluate all 4 RAGAS-style metrics in one call."""
    prompt = f"""
You are evaluating a Retrieval-Augmented Generation (RAG) system.

Question:
{query}

Retrieved Context:
{context}

Generated Answer:
{answer}

Reference Answer:
{reference_answer}

Evaluate these four metrics:
1. Faithfulness
2. Answer Relevance
3. Context Precision
4. Context Recall

Return in exactly this format:

Faithfulness Score: <1-5>
Faithfulness Explanation: <text>

Answer Relevance Score: <1-5>
Answer Relevance Explanation: <text>

Context Precision Score: <1-5>
Context Precision Explanation: <text>

Context Recall Score: <1-5>
Context Recall Explanation: <text>
"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )
            return response.text.strip()

        except errors.ServerError as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"Temporary server issue. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                return """Faithfulness Score: N/A
Faithfulness Explanation: Failed due to temporary server issue.

Answer Relevance Score: N/A
Answer Relevance Explanation: Failed due to temporary server issue.

Context Precision Score: N/A
Context Precision Explanation: Failed due to temporary server issue.

Context Recall Score: N/A
Context Recall Explanation: Failed due to temporary server issue."""


def extract_named_score(text, metric_name):
    """Extract numeric score for a named metric."""
    pattern = rf"{re.escape(metric_name)} Score:\s*(\d+)"
    match = re.search(pattern, text)
    if match:
        return int(match.group(1))
    return None


evaluation_results = []

print("\n" + "=" * 80)
print("PART D: RAGAS-STYLE EVALUATION RESULTS")
print("=" * 80)

for query, ref_answer in zip(test_questions_d, reference_answers):
    try:
        rag_result = rag_generate(query, embeddings, all_chunks, top_k=3)

        evaluation_text = evaluate_ragas_all_in_one(
            query=query,
            answer=rag_result["answer"],
            context=rag_result["context"],
            reference_answer=ref_answer
        )

        print("\n" + "=" * 80)
        print("Question:", query)
        print("\nGenerated Answer:")
        print(rag_result["answer"])
        print("\nEvaluation:")
        print(evaluation_text)

        evaluation_results.append({
            "Question": query,
            "Generated Answer": rag_result["answer"],
            "Faithfulness Score": extract_named_score(evaluation_text, "Faithfulness"),
            "Answer Relevance Score": extract_named_score(evaluation_text, "Answer Relevance"),
            "Context Precision Score": extract_named_score(evaluation_text, "Context Precision"),
            "Context Recall Score": extract_named_score(evaluation_text, "Context Recall")
        })

    except Exception as e:
        print(f"\nSkipping question due to error: {query}")
        print("Error:", e)

        evaluation_results.append({
            "Question": query,
            "Generated Answer": "N/A",
            "Faithfulness Score": None,
            "Answer Relevance Score": None,
            "Context Precision Score": None,
            "Context Recall Score": None
        })

df_results = pd.DataFrame(evaluation_results)

print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(df_results.to_string(index=False))

print("\n" + "=" * 80)
print("AVERAGE SCORES")
print("=" * 80)

for col in [
    "Faithfulness Score",
    "Answer Relevance Score",
    "Context Precision Score",
    "Context Recall Score"
]:
    avg = df_results[col].dropna().mean()
    print(f"{col}: {avg:.2f}" if pd.notna(avg) else f"{col}: N/A")

print("\n" + "=" * 80)
print("ANALYSIS")
print("=" * 80)
print("""
The RAG pipeline was evaluated on 10 test questions using RAGAS-style metrics:
faithfulness, answer relevance, context precision, and context recall.

Overall, the system performs strongly on concept-based questions because the retrieved
chunks align closely with the curated chapter-based corpus. Faithfulness is high when
answers remain grounded in retrieved context. Answer relevance is also strong because the
queries directly match the topics represented in the document set. Context precision and
context recall may vary slightly when supporting context is ranked above the most direct
definition.

A limitation is that retrieval can sometimes return related supporting chunks before the
best exact definition. This suggests that reranking or hybrid search could further improve
retrieval quality.
""")