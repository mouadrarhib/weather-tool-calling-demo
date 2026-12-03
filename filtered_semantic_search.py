from sentence_transformers import SentenceTransformer

from embedding_cache import load_or_create_embeddings
from pdf_ingestion import load_pdf_chunks


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

documents = load_pdf_chunks()

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu",
)

document_embeddings = load_or_create_embeddings(
    model,
    documents,
    MODEL_NAME,
)


def retrieve_passages(question, location="Casablanca", min_similarity=0.3, k=2):
    # Keep the positions of documents that apply.
    eligible_indices = [
        index
        for index, document in enumerate(documents)
        if document["location"] == location
        and document["status"] == "active"
    ]

    if not eligible_indices:
        return []

    # Only the question gets a new embedding for each search.
    question_embedding = model.encode(question)

    scores = model.similarity(
        question_embedding,
        document_embeddings[eligible_indices],
    )[0]

    ranked_positions = sorted(
        range(len(scores)),
        key=lambda position: float(scores[position]),
        reverse=True,
    )

    passages = []
    for position in ranked_positions[:k]:
        score = float(scores[position])
        if score < min_similarity:
            break

        document = documents[eligible_indices[position]]
        passages.append({
            "id": document["id"],
            "text": document["text"],
            "source": document["source"],
            "page": document["page"],
            "similarity": score,
        })

    return passages


def retrieve_passage(question, location="Casablanca", min_similarity=0.3):
    passages = retrieve_passages(
        question,
        location=location,
        min_similarity=min_similarity,
        k=1,
    )
    return passages[0] if passages else None


if __name__ == "__main__":
    questions = [
        "How can I cancel my booking?",
        "What is the cancellation fee?",
    ]

    for question in questions:
        passage = retrieve_passage(question)
        print("\nQuestion:", question)
        print("Retrieved:", passage)