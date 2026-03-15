import pandas as pd
import pickle
import os
from sentence_transformers import SentenceTransformer

def process_and_embed_data(raw_data_path, output_data_path):
    print("1. Loading raw dataset...")
    try:
        df = pd.read_csv(raw_data_path)
    except FileNotFoundError:
        print(f"Error: Could not find {raw_data_path}. Please check the path.")
        return

    print(f"Original dataset size: {len(df)} rows")

    # 2. Clean the Data
    # Drop rows missing crucial information to prevent app crashes
    df = df.dropna(subset=['title', 'author', 'description'])
    
    # Optional: Keep only English books if you have a 'language' column
    # df = df[df['language'] == 'eng'] 

    # Take a sample of 10,000 books for speed and memory efficiency
    if len(df) > 10000:
        df = df.sample(10000, random_state=42).reset_index(drop=True)
    
    print(f"Cleaned dataset size: {len(df)} rows")

    # 3. Create the "Rich Semantic String"
    # This is the secret sauce. Don't just embed the description; give the model context.
    df['semantic_text'] = (
        "Title: " + df['title'] + ". " +
        "Author: " + df['author'] + ". " +
        "Summary: " + df['description']
    )

    # 4. Generate Embeddings
    print("2. Loading Sentence-Transformers model...")
    # all-MiniLM-L6-v2 is small, fast, and highly effective for this task
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("3. Generating embeddings (This will take a few minutes)...")
    embeddings = model.encode(df['semantic_text'].tolist(), show_progress_bar=True)

    # 5. Save the Processed Data and Embeddings
    print("4. Saving processed data and embeddings...")
    os.makedirs(os.path.dirname(output_data_path), exist_ok=True)
    
    # We save everything in a dictionary to a pickle file for fast loading in the app
    save_data = {
        'dataframe': df[['title', 'author', 'description', 'cover_image_url']], # Keep only what UI needs
        'embeddings': embeddings
    }
    
    with open(output_data_path, 'wb') as f:
        pickle.dump(save_data, f)
        
    print(f"Success! Data saved to {output_data_path}")

if __name__ == "__main__":
    # Remove the "../" since you are running the command from the vibebook folder
    RAW_PATH = 'data/book_raw.csv' 
    OUTPUT_PATH = 'data/book_with_embeddings.pkl'
    
    # Run pipeline
    process_and_embed_data(RAW_PATH, OUTPUT_PATH)