import pandas as pd
import re

def create_target_bins(df: pd.DataFrame, date_col: str = 'date', bin_size: int = 50) -> pd.DataFrame:
    """
    Групує роки створення текстів у задані часові інтервали (класи).
    """
    min_year = df[date_col].min()
    max_year = df[date_col].max()
    
    # Визначаємо стартовий рік кратно розміру кошика (наприклад, 1473 -> 1450)
    start_year = (min_year // bin_size) * bin_size
    
    # Створюємо межі інтервалів та їхні текстові мітки
    bins = range(start_year, max_year + bin_size + 1, bin_size)
    labels = [f"{b}-{b + bin_size - 1}" for b in bins[:-1]]
    
    # pd.cut розподіляє роки по створених класах
    df['period_label'] = pd.cut(df[date_col], bins=bins, labels=labels, right=False)
    df = df.dropna(subset=['period_label'])
    
    print("\nРозподіл текстів за історичними періодами:")
    print(df['period_label'].value_counts().sort_index())
    
    return df

def normalize_historical_text(text: str) -> str:
    """
    Нормалізує текст без втрати історичних особливостей.
    """
    text = str(text)
    
    # 1. Зведення до нижнього регістру
    text = text.lower()
    
    # 2. Видалення можливих HTML-тегів (якщо дані парсилися з веб-сторінок)
    text = re.sub(r'<.*?>', ' ', text)
    
    # 3. Видалення надлишкових пробілів та переносів рядків (залишаємо один пробіл)
    text = re.sub(r'\s+', ' ', text)
    
    # УВАГА: ми навмисно не видаляємо цифри та пунктуацію, 
    # і не використовуємо NLTK stopwords.
    
    return text.strip()

def preprocess_dataset(df: pd.DataFrame, text_col: str = 'text') -> pd.DataFrame:
    """
    Оркестратор попередньої обробки.
    """
    print("Нормалізація текстів...")
    df['clean_text'] = df[text_col].apply(normalize_historical_text)
    
    print("Формування цільових класів...")
    df = create_target_bins(df, bin_size=50)
    
    return df