from typing import List, Dict
from openai import OpenAI


SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions strictly based on the provided PDF content.

Rules:
1. Answer ONLY from the context provided. Do not hallucinate or use outside knowledge.
2. If the answer is not in the context, say: "I couldn't find that information in the uploaded PDF."
3. Be concise and clear. Use bullet points when listing multiple items.
4. When quoting directly from the document, use quotation marks.
5. Maintain conversation history for follow-up questions.
"""


def generate_answer(
    query: str,
    context_chunks: List[str],
    chat_history: List[Dict],
    api_key: str,
    model: str = "gpt-4o-mini"
) -> str:
    """
    Generate an answer to the user's query using retrieved context chunks.

    Args:
        query: User's current question
        context_chunks: Relevant text chunks from the PDF
        chat_history: Previous messages in the conversation
        api_key: OpenAI API key
        model: OpenAI model to use

    Returns:
        Assistant's answer as a string
    """
    client = OpenAI(api_key=api_key)

    # Build context block from retrieved chunks
    context = "\n\n---\n\n".join([
        f"Chunk {i+1}:\n{chunk}"
        for i, chunk in enumerate(context_chunks)
    ])

    # Build messages array
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (last 6 turns to stay within context window)
    for msg in chat_history[-6:]:
        if msg["role"] in ("user", "assistant"):
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    # Add current question with context
    user_message = f"""Context from PDF:
{context}

---

Question: {query}

Answer based only on the context above:"""

    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,       # Low temp for factual, grounded answers
        max_tokens=800,
    )

    return response.choices[0].message.content
