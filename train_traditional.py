import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from feature_extraction import build_feature_pipeline
from data_loader import load_and_clean_data
from preprocessing import preprocess_dataset
from dataset_builder import split_dataset

def train_traditional_model(X_train, y_train, model_type='logistic'):
    print(f"Ініціалізація моделі: {model_type}")
    
    if model_type == 'logistic':
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    elif model_type == 'rf':
        clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
    else:
        raise ValueError("Невідомий тип моделі")

    # Обмеження кількості ознак для економії пам'яті
    feature_pipeline = build_feature_pipeline(max_word_features=3000, max_char_features=3000)
    
    pipeline = Pipeline([
        ('features', feature_pipeline),
        ('classifier', clf)
    ])
    
    print("Початок навчання...")
    pipeline.fit(X_train, y_train)
    print("Навчання завершено.")
    return pipeline

if __name__ == "__main__":
    dataset_path = "textage_large.csv"
    df = load_and_clean_data(dataset_path)
    df_processed = preprocess_dataset(df)
    train_df, _, _ = split_dataset(df_processed)
    
    X_train = train_df['clean_text']
    y_train = train_df['period_label']
    
    # Навчання логістичної регресії
    model_lr = train_traditional_model(X_train, y_train, model_type='logistic')
    joblib.dump(model_lr, 'model_traditional_lr.pkl')
    
    # Навчання випадкового лісу (можна закоментувати для швидкості)
    model_rf = train_traditional_model(X_train, y_train, model_type='rf')
    joblib.dump(model_rf, 'model_traditional_rf.pkl')
    print("Класичні моделі успішно збережено.")