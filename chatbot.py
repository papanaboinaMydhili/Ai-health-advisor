from sentence_transformers import SentenceTransformer
import faiss
from knowledge_base import knowledge_base

# -----------------------------
# Embedding Model
# -----------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
for disease, tips in knowledge_base.items():
    for tip in tips:
        documents.append(f"{disease}: {tip}")

doc_embeddings = embedder.encode(documents, convert_to_numpy=True)

# -----------------------------
# FAISS Index
# -----------------------------
index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(doc_embeddings)

# -----------------------------
# Retrieve relevant tips
# -----------------------------
def retrieve_docs(query, k=5):

    q_emb = embedder.encode([query], convert_to_numpy=True)

    distances, indices = index.search(q_emb, k)

    results = []

    for i in indices[0]:
        text = documents[i]

        if ":" in text:
            text = text.split(":",1)[1].strip()

        if text not in results:
            results.append(text)

    return results


# -----------------------------
# Detect disease in query
# -----------------------------
def detect_disease(query):

    query_lower = query.lower()

    for disease in knowledge_base.keys():
        if disease.lower() in query_lower:
            return disease

    return None


# -----------------------------
# Chatbot Response
# -----------------------------
def chatbot_response(query):

    disease = detect_disease(query)

    if disease:

        tips = knowledge_base[disease]

        definition = tips[0]
        suggestions = tips[1:]

        response = f"{definition}\n\nHere are some healthy lifestyle suggestions:\n\n"

        for tip in suggestions:
            response += f"• {tip}\n\n"

        return response

    tips = retrieve_docs(query)

    response = "Here are some general health tips:\n\n"

    for tip in tips:
        response += f"• {tip}\n\n"

    return response