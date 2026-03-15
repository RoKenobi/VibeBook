# VibeBook: Semantic Book Recommender

VibeBook is a content-based recommendation system that moves beyond keyword matching to understand the emotional and thematic "vibe" of a user's request. By utilizing State-of-the-Art NLP, it maps natural language queries into a high-dimensional vector space to find books with the most similar semantic meaning.

## 🚀 Key Features
- **Semantic Understanding:** Handles complex emotional queries like "starting over after loss" or "existential dread in space."
- **Local Inference:** Uses a local Sentence-Transformers model, requiring no external API calls for the recommendation engine.
- **Interactive UI:** Built with Streamlit for a fast, responsive user experience.
- **Fast Similarity Search:** Employs Cosine Similarity over pre-computed embeddings for near-instant results.

## 🛠️ Tech Stack
- **Language:** Python
- **ML Libraries:** Sentence-Transformers (all-MiniLM-L6-v2), Scikit-Learn, NumPy
- **Data Handling:** Pandas
- **Frontend:** Streamlit

## 🏗️ Project Architecture

    vibebook/
    ├── data/                   # Raw CSV and pre-computed .pkl embeddings
    ├── src/
    │   ├── embedder.py         # Data preprocessing and vector generation
    │   └── recommender.py      # Similarity logic & search engine
    ├── app.py                  # Streamlit UI
    └── requirements.txt        # Dependency management

## 📈 Performance & Methodology
The system uses the **all-MiniLM-L6-v2** model to encode 4,700+ book descriptions into 384-dimensional vectors. When a user enters a query, the query is embedded into the same vector space, and the system calculates the Cosine Similarity across the entire dataset.



## 🔧 Installation & Usage

    # 1. Clone the repository
    git clone https://github.com/yourusername/vibebook.git
    
    # 2. Install dependencies
    pip install -r requirements.txt
    
    # 3. Generate embeddings
    python src/embedder.py
    
    # 4. Run the app
    streamlit run app.py
