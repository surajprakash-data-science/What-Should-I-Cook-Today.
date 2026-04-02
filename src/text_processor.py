import spacy
import re

class TextProcessor:
    def __init__(self, spacy_model: str, exclude_words: list):
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            raise ImportError(f"spaCy model '{spacy_model}' not found. Run 'python -m spacy download {spacy_model}'")
        self.exclude_words = set(exclude_words)

    def clean_text(self, text: str) -> list:
        # Handle potential NaN or non-string values
        if not isinstance(text, str):
            return []
        
        text = re.sub(r'[\n\t]+', ' ', re.sub(r'\s+', ' ', str(text))).strip().lower()
        doc = self.nlp(text)

        tokens = [
            token.lemma_ for token in doc
            if not token.is_stop 
            and not token.is_punct 
            and not token.like_num
            and token.is_alpha
            and token.lemma_ not in self.exclude_words
        ]   
        return tokens
    
    def simple_tokenizer(self, text):
        if not isinstance(text, str):
            return []
        doc = self.nlp(str(text).lower())
        return [token.text for token in doc if not token.is_space]