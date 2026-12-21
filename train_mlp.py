import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from feature_extraction import build_feature_pipeline
from data_loader import load_and_clean_data
from preprocessing import preprocess_dataset
from dataset_builder import split_dataset

def train_mlp_model(X_train, y_train):
    print("Ініціалізація багатошарового перцептрона (MLP) з оптимізованими параметрами...")
    
    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        solver='adam',
        alpha=0.001,               
        batch_size=128,            
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=100,              
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,       
        random_state=42,
        verbose=True
    )

    # Запит 16 000 ознак (8000 слів + 8000 символів) з оновленого feature_extraction
    feature_pipeline = build_feature_pipeline(max_word_features=8000, max_char_features=8000)
    
    pipeline = Pipeline([
        ('features', feature_pipeline),
        ('classifier', mlp)
    ])
    
    print("Початок навчання нейромережі...")
    pipeline.fit(X_train, y_train)
    return pipeline

if __name__ == "__main__":
    dataset_path = "textage_large.csv"
    
    df = load_and_clean_data(dataset_path)
    if df is not None:
        df_processed = preprocess_dataset(df)
        train_df, _, _ = split_dataset(df_processed)
        
        X_train = train_df['clean_text']
        y_train = train_df['period_label']
        
        print("Кодування цільової змінної...")
        le = LabelEncoder()
        y_train_encoded = le.fit_transform(y_train)
        joblib.dump(le, 'label_encoder_mlp.pkl')
        
        model_mlp = train_mlp_model(X_train, y_train_encoded)
        joblib.dump(model_mlp, 'model_mlp.pkl')
        print("Оптимізована модель MLP успішно збережена. Запустіть evaluate.py для перевірки метрик.")