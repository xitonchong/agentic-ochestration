'''
reference: 
1. https://docs.langchain.com/oss/python/langchain/knowledge-base#4-retrievers


setup: 
pgvector_docker.sh
'''


from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
from langchain_postgres import PGVector
from langchain_core.documents import Document 

load_dotenv()
OPEN_AI_EMBEDDING = os.getenv('OPEN_AI_EMBEDDINGS')

connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"  # Uses psycopg3!
collection_name = "my_docs"

embeddings = OpenAIEmbeddings(model=OPEN_AI_EMBEDDING, check_embedding_ctx_length=False)

result = embeddings.embed_query("hello world")
print("Embedding dimensions:", len(result))
print("First 5 values:", result[:5])

# vector store 
vector_store = PGVector( 
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
    use_jsonb=True,
)


# docs = [
#     Document(
#         page_content="there are cats in the pond",
#         metadata={"id": 1, "location": "pond", "topic": "animals"},
#     ),
#     Document(
#         page_content="ducks are also found in the pond",
#         metadata={"id": 2, "location": "pond", "topic": "animals"},
#     ),
#     Document(
#         page_content="fresh apples are available at the market",
#         metadata={"id": 3, "location": "market", "topic": "food"},
#     ),
#     Document(
#         page_content="the market also sells fresh oranges",
#         metadata={"id": 4, "location": "market", "topic": "food"},
#     ),
#     Document(
#         page_content="the new art exhibit is fascinating",
#         metadata={"id": 5, "location": "museum", "topic": "art"},
#     ),
#     Document(
#         page_content="a sculpture exhibit is also at the museum",
#         metadata={"id": 6, "location": "museum", "topic": "art"},
#     ),
#     Document(
#         page_content="a new coffee shop opened on Main Street",
#         metadata={"id": 7, "location": "Main Street", "topic": "food"},
#     ),
#     Document(
#         page_content="the book club meets at the library",
#         metadata={"id": 8, "location": "library", "topic": "reading"},
#     ),
#     Document(
#         page_content="the library hosts a weekly story time for kids",
#         metadata={"id": 9, "location": "library", "topic": "reading"},
#     ),
#     Document(
#         page_content="a cooking class for beginners is offered at the community center",
#         metadata={"id": 10, "location": "community center", "topic": "classes"},
#     ),
# ]

# vector_store.add_documents(docs, ids=[doc.metadata["id"] for doc in docs])

# method to query based on id
results = vector_store.similarity_search(
    "kitty", k=10, filter={"id": {"$in": [1, 5, 2, 9]}}
)
for doc in results:
    print(f"* {doc.page_content} [{doc.metadata}]")


print('\nusing retriever....\n')
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,           # number of docs to return
        "fetch_k": 20,    # candidate pool size fetched before MMR re-ranking
        "lambda_mult": 0.5,  # 0 = max diversity, 1 = max relevance (default 0.5)
        "filter": {"location": "pond"},  # optional metadata filter
    }
)

docs = mmr_retriever.invoke("kitty")
for doc in docs: 
    print(f"* {doc.page_content}, [{doc.metadata}]")