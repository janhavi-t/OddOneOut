
import os
from dotenv import load_dotenv
from google import genai

from rag.retriever import retrieve_knowledge


# Load environment variables from the project root
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in the .env file.")

client = genai.Client(api_key=api_key)


def generate_explanation(transaction):
    query = (
        f"Transaction amount {transaction['amount']}, "
        f"hour {transaction['transaction_hour']}, "
        f"location mismatch {transaction['location_mismatch']}"
    )

    # Retrieve relevant financial-risk knowledge
    retrieved_docs = retrieve_knowledge(query, top_k=3)

    context = "\n\n".join(
        item["content"] for item in retrieved_docs
    )

    prompt = f"""
You are a financial transaction risk analysis assistant.

Explain the transaction using the retrieved knowledge.
Never claim that a transaction is definitely fraudulent.
Explain relevant risk indicators and recommend human review.

TRANSACTION DETAILS:
Amount: {transaction['amount']}
Transaction hour: {transaction['transaction_hour']}
Location mismatch: {transaction['location_mismatch']}
ML classification: {transaction['status']}
Relative anomaly score: {transaction['risk_score']}/100

RETRIEVED KNOWLEDGE:
{context}

Write a clear explanation in 3-5 sentences.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":
    sample_transaction = {
        "amount": 85000,
        "transaction_hour": 2,
        "location_mismatch": 1,
        "status": "Unusual",
        "risk_score": 92.5
    }

    print("\nGemini RAG Explanation:\n")
    print(generate_explanation(sample_transaction))
