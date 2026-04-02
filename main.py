import pandas as pd
import yaml
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec
# Importing modules
from src.model_trainer import train_recipe_model, get_avg_vector
from src.text_processor import TextProcessor
from src.logger import get_logger

logger = get_logger("RECIPE_APP")

def main():
    # Load configuration
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load data
    logger.info("Loading data...")
    df = pd.read_csv(config['paths']['data_path'])
    
    df['prep_time'] = df['prep_time'].fillna('Within 40 M')
    df['course'] = df['course'].fillna('Lunch')
    df.drop_duplicates(inplace=True)

    # Initialize text processor
    text_processor = TextProcessor(config['nlp']['spacy_model'], config['nlp']['exclude_words'])

    # Feature Engineering (Combine columns)
    logger.info("Combining features and processing text...")
    # Creating the combined string for better search accuracy
    df['combined_features'] = df['name'] + " " + df['ingredients'].fillna('')
    df['processed_tokens'] = df['combined_features'].apply(text_processor.clean_text)
    
    # Model Loading or Training
    model_path = config['paths']['model_path']
    if os.path.exists(model_path):
        logger.info("Loading existing model...")
        model = Word2Vec.load(model_path)
    else:
        logger.info("Training new model...")
        model = train_recipe_model(df['processed_tokens'], config['model_params'])
        model.save(model_path)
        logger.info(f"Model saved to {model_path}")
    
    # Pre-calculate Recipe Vectors
    logger.info("Calculating recipe vectors...")
    recipe_vectors = np.array([get_avg_vector(t, model) for t in df['processed_tokens']])
    
    print("\n--- Recipe Search Engine Ready ---")
    while True:
        user_input = input("\nEnter ingredients (or 'q' to quit): ")
        if user_input.lower() == 'q': break
        
        # Process user input
        user_tokens = text_processor.clean_text(user_input)
        user_vec = get_avg_vector(user_tokens, model).reshape(1, -1)

        # Fast Similarity calculation using Matrix math instead of loops
        scores = cosine_similarity(user_vec, recipe_vectors).flatten()
        
        # Get top 5
        top_indices = scores.argsort()[-5:][::-1]
        
        print("\nTop 5 Recommendations:")
        for idx in top_indices:
            print(f"- {df.iloc[idx]['name']} (Match: {scores[idx]:.2f})")
    
if __name__ == "__main__":
    main()