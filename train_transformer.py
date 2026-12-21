import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
from data_loader import load_and_clean_data
from preprocessing import preprocess_dataset
from dataset_builder import split_dataset
import joblib

class HistoricalTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        # Токенізація текстів
        self.encodings = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=max_length)
        self.labels = labels.tolist()

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def train_transformer():
    print("Підготовка даних для Transformer...")
    dataset_path = "textage_large.csv"
    df = load_and_clean_data(dataset_path)
    df_processed = preprocess_dataset(df)
    train_df, val_df, _ = split_dataset(df_processed)

    # Трансформери вимагають числових міток класів (0, 1, 2...), тому кодуємо наші часові періоди
    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(train_df['period_label'])
    val_labels = label_encoder.transform(val_df['period_label'])
    
    # Зберігаємо енкодер, щоб у майбутньому перетворювати числа назад у періоди
    joblib.dump(label_encoder, 'label_encoder_transformer.pkl')
    num_labels = len(label_encoder.classes_)

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    # Формування датасетів у форматі PyTorch
    train_dataset = HistoricalTextDataset(train_df['clean_text'], train_labels, tokenizer)
    val_dataset = HistoricalTextDataset(val_df['clean_text'], val_labels, tokenizer)

    training_args = TrainingArguments(
            output_dir='./results_transformer',
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_steps=50,
            eval_strategy="epoch",  # Оновлений параметр
            save_strategy="epoch",
            load_best_model_at_end=True,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    print("Початок fine-tuning моделі Transformer (бажано наявність GPU)...")
    trainer.train()
    
    # Збереження натренованої моделі та токенізатора
    model.save_pretrained("./historical_transformer_model")
    tokenizer.save_pretrained("./historical_transformer_model")
    print("Модель Transformer успішно збережено у папку ./historical_transformer_model.")

if __name__ == "__main__":
    train_transformer()