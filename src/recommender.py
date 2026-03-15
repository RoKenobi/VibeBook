import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class VibeRecommender:
    def __init__(self, data_path):
        """Loads the pre-computed embeddings and the embedding model."""
        self.data_path = data_path
        self.df = None
        self.embeddings = None
        self.model = None
        self._load_resources()

    def _load_resources(self):
        # Load the dataframe and vectors
        try:
            with open(self.data_path, 'rb') as f:
                data = pickle.load(f)
                self.df = data['dataframe']
                self.embeddings = data['embeddings']
        except FileNotFoundError:
            raise Exception(f"Processed data not found at {self.data_path}. Run embedder.py first.")

        # Load the exact same model used for embedding
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def get_recommendations(self, user_vibe, top_k=5):
        """Encodes the user vibe and finds the most similar books."""
        if not user_vibe.strip():
            return []

        # 1. Embed the user's vibe
        vibe_vector = self.model.encode([user_vibe])

        # 2. Calculate cosine similarity against all book vectors
        # Returns a 2D array, so we grab the first row [0]
        similarities = cosine_similarity(vibe_vector, self.embeddings)[0]

        # 3. Get the indices of the top K matches
        # argsort sorts ascending, so we reverse it [::-1] and slice [:top_k]
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # 4. Format the results
        results = []
        for idx in top_indices:
            row = self.df.iloc[idx]
            match_percentage = round(similarities[idx] * 100, 1)
            results.append({
                'title': row['title'],
                'author': row['author'],
                'description': row['description'],
                'cover_url': row.get('cover_image_url', ''), # Use .get in case column is missing
                'match_score': match_percentage
            })

        return results