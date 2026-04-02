from gensim.models import Word2Vec
import numpy as np
import logging

logger = logging.getLogger("RECIPE_APP")

def train_recipe_model(sentences: list, params: dict) -> Word2Vec:
    logger.info(f"Training Word2Vec model with {len(sentences)} recipes...")
    model = Word2Vec(sentences=sentences, **params)
    logger.info("Model training completed.")
    return model

def get_avg_vector(tokens: list, model: Word2Vec) -> np.ndarray:
    vectors = [model.wv[word] for word in tokens if word in model.wv]
    if not vectors:
        logger.warning(f"None of the tokens {tokens} were found in the model vocabulary.")
        return np.zeros(model.vector_size)  
    return np.mean(vectors, axis=0)