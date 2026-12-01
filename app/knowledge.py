from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from google import genai
from app.config import settings

@lru_cache()
def clients():
    if not settings.gemini_api_key or not settings.pinecone_api_key:
        raise ValueError("Gemini and Pinecone API keys must be set in the environment variables.")
    return genai.Client(api_key=settings.gemini_api_key), Pinecone(api_key=settings.pinecone_api_key)


def ensure_index():
    _, pc = clients()
    if not pc.has_index(settings.pinecone_index):
        pc.create_index(name=settings.pinecone_index, dimension=1536, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    return pc.Index(settings.pinecone_index)


def embed(texts, task_type="RETRIEVAL_DOCUMENT"):
    ai, _ = clients()
    return [x.values for text in texts for x in ai.models.embed_content(model=settings.gemini_embed_model, contents=text, config={"task_type": task_type, "output_dimensionality": 1536}).embeddings]



def search_kb(query, top_k=5):
    index = ensure_index()
    vector = embed([query], task_type="RETRIEVAL_QUERY")[0]
    result = index.query(vector=vector, top_k=top_k, include_metadata=True)
    return [{'page': m.metadata.get('page'), 'text': m.metadata.get('text',''), 'score': round(m.score,3), 'source': 'Gale Encyclopedia (2002)'} for m in result.matches if m.score >= 0.30]