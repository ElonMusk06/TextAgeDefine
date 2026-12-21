import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

class StylometricExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        features = []
        for text in X:
            text_str = str(text)
            words = re.findall(r'\b\w+\b', text_str.lower())
            sentences = [s for s in re.split(r'[.!?]+', text_str) if len(s.strip()) > 0]
            
            total_words = len(words)
            total_sentences = max(1, len(sentences))
            unique_words = len(set(words))
            
            avg_sentence_len = total_words / total_sentences
            avg_word_len = sum(len(w) for w in words) / max(1, total_words)
            ttr = (unique_words / total_words) if total_words > 0 else 0
            punct_density = len(re.findall(r'[,;:\-\–\—]', text_str)) / max(1, total_words)
            
            features.append([total_words, total_sentences, avg_sentence_len, avg_word_len, ttr, punct_density])
        return np.array(features)

def build_feature_pipeline(max_word_features=8000, max_char_features=8000):
    word_tfidf = TfidfVectorizer(
        analyzer='word', 
        ngram_range=(1, 2), 
        max_features=max_word_features, 
        sublinear_tf=True
    )
    char_tfidf = TfidfVectorizer(
        analyzer='char', 
        ngram_range=(2, 6), 
        max_features=max_char_features, 
        sublinear_tf=True
    )
    
    # Застосування нормалізації до числових стилометричних метрик
    stylometric_pipeline = Pipeline([
        ('extractor', StylometricExtractor()),
        ('scaler', StandardScaler())
    ])
    
    pipeline = FeatureUnion([
        ('word_tfidf', word_tfidf),
        ('char_tfidf', char_tfidf),
        ('stylometrics', stylometric_pipeline)
    ])
    return pipeline