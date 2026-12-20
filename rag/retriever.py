
import os
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_FILE = os.path.join(
    os.path.dirname(__file__),
    "..",
    "knowledge_base",
    "risk_guide.txt"
)


def load_knowledge():
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as file:
        content = file.read()

    sections = re.split(r"\n(?=\d+\.\s)", content)

    return [
        section.strip()
        for section in sections
        if section.strip()
    ]


def retrieve_knowledge(query, top_k=3):
    documents = load_knowledge()

    if not documents:
        return []

    vectorizer = TfidfVectorizer(stop_words="english")

    document_vectors = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        document_vectors
    ).flatten()

    best_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for index in best_indices:
        if similarities[index] > 0:
            results.append({
                "content": documents[index],
                "similarity": float(similarities[index])
            })

    return results


if __name__ == "__main__":
    test_query = "Large transactions made at unusual hours"
    results = retrieve_knowledge(test_query)

    print("\nRetrieved Knowledge:\n")

    for result in results:
        print(result["content"])
        print("Similarity:", round(result["similarity"], 3))
        print("-" * 50)
