from agent.rag.retrieval import TFIDFRetriever

retriever = TFIDFRetriever()
results = retriever.retrieve("What is the return policy for Beverages?", top_k=3)

for r in results:
    print(f"{r['id']}: {r['score']:.3f}")
    print(f"  {r['content'][:100]}")