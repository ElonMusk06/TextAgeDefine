import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def split_dataset(df: pd.DataFrame, 
                  text_col: str = 'clean_text', 
                  target_col: str = 'period_label', 
                  group_col: str = 'author', 
                  test_size: float = 0.15, 
                  val_size: float = 0.15, 
                  random_state: int = 42):
    """
    Розбиває датасет на train, validation та test без витоку даних (за авторами).
    """
    print("Початок розбиття датасету за авторами...")
    
    # Видаляємо записи, де відсутній автор, текст або цільова мітка
    df = df.dropna(subset=[group_col, target_col, text_col]).copy()
    
    # 1. Відділяємо тестову вибірку (Test)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, y=df[target_col], groups=df[group_col]))
    
    train_val_df = df.iloc[train_val_idx].copy()
    test_df = df.iloc[test_idx].copy()
    
    # 2. Відділяємо валідаційну вибірку (Validation) від залишкових даних (Train + Val)
    # Коригуємо пропорцію валідації відносно розміру train_val_df
    val_fraction = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_state)
    
    train_idx, val_idx = next(gss_val.split(train_val_df, y=train_val_df[target_col], groups=train_val_df[group_col]))
    
    train_df = train_val_df.iloc[train_idx].copy()
    val_df = train_val_df.iloc[val_idx].copy()
    
    # 3. Перевірка на витік даних (Data Leakage Check)
    train_authors = set(train_df[group_col])
    val_authors = set(val_df[group_col])
    test_authors = set(test_df[group_col])
    
    leak_train_test = train_authors.intersection(test_authors)
    leak_train_val = train_authors.intersection(val_authors)
    
    if leak_train_test or leak_train_val:
        raise ValueError("КРИТИЧНА ПОМИЛКА: Виявлено перетин авторів між вибірками!")
        
    print("\nСтатистика розбиття:")
    print(f"Train: {len(train_df)} текстів ({len(train_authors)} унікальних авторів)")
    print(f"Validation: {len(val_df)} текстів ({len(val_authors)} унікальних авторів)")
    print(f"Test: {len(test_df)} текстів ({len(test_authors)} унікальних авторів)")
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    # Тестовий блок для перевірки роботи модуля
    # Імпортуємо попередні модулі для створення повного пайплайну
    from data_loader import load_and_clean_data
    from preprocessing import preprocess_dataset
    
    dataset_path = "textage_large.csv" 
    
    # 1. Завантаження
    df = load_and_clean_data(dataset_path)
    
    if df is not None:
        # 2. Попередня обробка
        df_processed = preprocess_dataset(df)
        
        # 3. Розбиття на вибірки
        train_df, val_df, test_df = split_dataset(df_processed)
        
        # Збереження підготовлених даних для наступних етапів (опціонально)
        # train_df.to_csv("train.csv", index=False)
        # val_df.to_csv("val.csv", index=False)
        # test_df.to_csv("test.csv", index=False)