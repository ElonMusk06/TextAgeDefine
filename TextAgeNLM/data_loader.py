import pandas as pd

def load_and_clean_data(filepath: str, min_text_length: int = 150) -> pd.DataFrame:
    """
    Завантажує датасет TextAge та проводить базове структурне очищення.
    """
    print(f"Завантаження даних з {filepath}...")
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Помилка завантаження файлу: {e}")
        return None
    
    initial_shape = df.shape
    
    # 1. Видалення записів із пропущеними критичними значеннями
    df = df.dropna(subset=['text', 'date', 'author'])
    
    # 2. Видалення повних дублікатів за текстом
    df = df.drop_duplicates(subset=['text'])
    
    # 3. Фільтрація надто коротких текстів (менше min_text_length символів)
    # Короткі фрази не дозволяють адекватно оцінити стилістику та частотність n-грам
    df['text_length'] = df['text'].str.len()
    df = df[df['text_length'] >= min_text_length]
    
    # 4. Приведення дати до цілочисельного формату
    df['date'] = pd.to_numeric(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df['date'] = df['date'].astype(int)
    
    final_shape = df.shape
    print(f"Початковий розмір: {initial_shape}, Після очищення: {final_shape}")
    print(f"Видалено {initial_shape[0] - final_shape[0]} некоректних записів.")
    
    return df
if __name__ == "__main__":
    # Вкажи правильний шлях до завантаженого датасету у твоїй папці TextAgeNLM
    dataset_path = "textage_large.csv" 
    
    # Виклик функції для тестування
    df_cleaned = load_and_clean_data(dataset_path)
    
    if df_cleaned is not None:
        print("\nПерші 5 рядків очищеного датасету:")
        print(df_cleaned.head())