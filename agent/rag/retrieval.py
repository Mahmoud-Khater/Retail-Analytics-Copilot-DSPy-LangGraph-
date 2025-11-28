"""TF-IDF based document retrieval system."""
import os
from pathlib import Path
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentChunk:
    """Represents a document chunk with metadata."""
    
    def __init__(self, id: str, content: str, source: str):
        self.id = id
        self.content = content
        self.source = source


class TFIDFRetriever:
    """Simple TF-IDF based document retriever."""
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
        self.doc_vectors = None
        self._load_and_chunk_documents()
    
    def _load_and_chunk_documents(self):
        """Load documents and split into chunks."""
        for doc_file in self.docs_dir.glob("*.md"):
            with open(doc_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split by double newlines (paragraphs) or sections
            sections = content.split('\n\n')
            source_name = doc_file.stem
            
            for idx, section in enumerate(sections):
                section = section.strip()
                if len(section) > 20:  # Skip very short sections
                    chunk_id = f"{source_name}::chunk{idx}"
                    self.chunks.append(DocumentChunk(chunk_id, section, source_name))
        
        # Build TF-IDF vectors
        if self.chunks:
            corpus = [chunk.content for chunk in self.chunks]
            self.doc_vectors = self.vectorizer.fit_transform(corpus)
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve top-k relevant chunks for query.
        
        Returns:
            List of dicts with 'id', 'content', 'source', 'score'
        """
        if not self.chunks or self.doc_vectors is None:
            return []
        
        # Vectorize query
        query_vec = self.vectorizer.transform([query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vec, self.doc_vectors)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                'id': chunk.id,
                'content': chunk.content,
                'source': chunk.source,
                'score': float(similarities[idx])
            })
        
        return results
    
    def get_all_chunk_ids(self) -> List[str]:
        """Get all chunk IDs in the corpus."""
        return [chunk.id for chunk in self.chunks]