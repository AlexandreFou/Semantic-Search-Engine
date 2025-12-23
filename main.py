from sentence_transformers import SentenceTransformer
import math

model = SentenceTransformer('all-MiniLM-L6-v2')

documents =[
    "The quick brown fox jumps over the lazy dog.",
    "A fast, dark-colored fox leaps above a sleepy canine.",   
    "LLM models are transforming natural language processing tasks."
]

embeddings = model.encode(documents)

def cosine_similarity(a, b):
    dot_product = sum(x*y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(y*y for y in b))
    return dot_product / (norm_a * norm_b)

query = "A swift fox jumps over a tired dog."
query_embedding = model.encode(query)

similarities = [cosine_similarity(query_embedding, doc_embedding) for doc_embedding in embeddings]
best_score = similarities.index(max(similarities))
print(f"Most similar document: {documents[best_score]}")