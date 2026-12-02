import os
import re
import joblib
import torch
import numpy as np
import pandas as pd
import streamlit as st
from feature_extraction import StylometricExtractor

st.set_page_config(page_title="TextAge NLP Analyzer", layout="wide")

@st.cache_resource
def load_mlp_assets():
    try:
        model = joblib.load('model_mlp.pkl')
        le = joblib.load('label_encoder_mlp.pkl')
        return model, le
    except Exception:
        return None, None

@st.cache_resource
def load_bert_assets():
    bert_dir = './distilbert_textage'
    if not os.path.exists(bert_dir):
        return None, None, None
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        model = AutoModelForSequenceClassification.from_pretrained(bert_dir)
        model.eval()
        classes = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        return model, tokenizer, np.array(classes)
    except Exception as e:
        st.sidebar.error(f"Помилка завантаження DistilBERT: {e}")
        return None, None, None

def predict_text_probs(text: str, model_type: str, mlp_assets, bert_assets):
    if model_type == "MLP (TF-IDF + Стилометрія)":
        model, le = mlp_assets
        probs = model.predict_proba(pd.Series([text]))[0]
        classes = le.inverse_transform(model.classes_)
        return classes, probs
    else:
        model, tokenizer, classes = bert_assets
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).numpy()[0]
        return classes, probs

def calculate_stylometrics(text: str) -> dict:
    words = re.findall(r'\b\w+\b', text.lower())
    sentences = [s for s in re.split(r'[.!?]+', text) if len(s.strip()) > 0]
    
    total_words = len(words)
    total_sentences = max(1, len(sentences))
    unique_words = len(set(words))
    
    avg_sentence_len = total_words / total_sentences
    avg_word_len = sum(len(w) for w in words) / max(1, total_words)
    ttr = (unique_words / total_words) * 100 if total_words > 0 else 0
    punctuation_count = len(re.findall(r'[,;:\-\–\—]', text))
    punct_density = (punctuation_count / max(1, total_words)) * 100
    
    return {
        "total_words": total_words,
        "total_sentences": total_sentences,
        "avg_sentence_len": avg_sentence_len,
        "avg_word_len": avg_word_len,
        "ttr": ttr,
        "punct_density": punct_density
    }

def analyze_chunks(text: str, model_type: str, mlp_assets, bert_assets, chunk_words=250):
    words = text.split()
    if len(words) <= chunk_words:
        return None
    
    chunks = [' '.join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]
    chunk_probs = []
    classes = None
    
    for chunk in chunks:
        classes, probs = predict_text_probs(chunk, model_type, mlp_assets, bert_assets)
        chunk_probs.append(probs)
        
    df_chunks = pd.DataFrame(chunk_probs, columns=classes)
    df_chunks.index = [f"Фрагмент {i+1}" for i in range(len(chunks))]
    return df_chunks

mlp_assets = load_mlp_assets()
bert_assets = load_bert_assets()

available_models = []
if mlp_assets[0] is not None:
    available_models.append("MLP (TF-IDF + Стилометрія)")
if bert_assets[0] is not None:
    available_models.append("Трансформер DistilBERT")

st.sidebar.header("Налаштування моделі")
if available_models:
    selected_model = st.sidebar.radio("Оберіть модель класифікації:", available_models)
else:
    selected_model = None
    st.error("Не знайдено жодної збереженої моделі у директорії проєкту.")

st.title("Аналізатор хронологічної атрибуції англомовних текстів")
st.markdown(f"**Активна архітектура:** `{selected_model}`")

if selected_model:
    user_text = st.text_area("Введіть або вставте текст англійською мовою:", height=200)
    
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        enable_chunking = st.checkbox("Увімкнути пофрагментний аналіз для довгих текстів", value=True)
    with col_opt2:
        chunk_size = st.slider("Розмір фрагмента (слів)", min_value=100, max_value=350, value=250, step=50)

    if st.button("Проаналізувати текст", type="primary"):
        if len(user_text.strip()) < 100:
            st.warning("Введіть більший фрагмент тексту (щонайменше 100 слів) для забезпечення релевантності результатів.")
        else:
            with st.spinner("Аналіз тексту та розрахунок ймовірностей..."):
                stats = calculate_stylometrics(user_text)
                
                # Якщо увімкнено чанкінг і текст довгий — усереднюємо ймовірності по фрагментах
                df_chunks = None
                if enable_chunking and stats['total_words'] > chunk_size:
                    df_chunks = analyze_chunks(user_text, selected_model, mlp_assets, bert_assets, chunk_words=chunk_size)
                    classes = df_chunks.columns.values
                    probabilities = df_chunks.mean(axis=0).values
                else:
                    classes, probabilities = predict_text_probs(user_text, selected_model, mlp_assets, bert_assets)
                
                prob_df = pd.DataFrame({'Період': classes, 'Ймовірність': probabilities})
                prob_df = prob_df.sort_values(by='Ймовірність', ascending=False).reset_index(drop=True)
                
                top_period = prob_df.loc[0, 'Період']
                top_prob = prob_df.loc[0, 'Ймовірність']
                
                st.markdown("---")
                st.success(f"**Основний прогнозований період:** {top_period} (Впевненість моделі: {top_prob*100:.2f}%)")
                
                tab1, tab2, tab3 = st.tabs(["Розподіл ймовірностей", "Пофрагментна динаміка", "Стилометричний профіль"])
                
                with tab1:
                    col_top, col_chart = st.columns([1, 2])
                    with col_top:
                        st.markdown("### Топ-3 найбільш ймовірних періоди")
                        for idx in range(min(3, len(prob_df))):
                            p = prob_df.loc[idx, 'Період']
                            val = prob_df.loc[idx, 'Ймовірність']
                            st.write(f"**{p}** — {val*100:.1f}%")
                            st.progress(float(val))
                    
                    with col_chart:
                        st.markdown("### Повний розподіл за століттями")
                        chart_data = prob_df.sort_values(by='Період').set_index('Період')
                        st.bar_chart(chart_data['Ймовірність'])
                
                with tab2:
                    if df_chunks is not None:
                        st.markdown(f"### Зміна ймовірностей по фрагментах ({chunk_size} слів/блок)")
                        st.line_chart(df_chunks)
                        st.markdown("### Таблиця спрогнозованих класів для кожного блоку")
                        top_per_chunk = df_chunks.idxmax(axis=1)
                        st.dataframe(pd.DataFrame({"Прогнозований період": top_per_chunk}))
                    else:
                        st.info("Текст надто короткий для пофрагментного розбиття або функція вимкнена.")
                
                with tab3:
                    st.markdown("### Кількісні характеристики стилю")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Всього слів", stats['total_words'])
                    c2.metric("Всього речень", stats['total_sentences'])
                    c3.metric("Сер. довжина речення", f"{stats['avg_sentence_len']:.1f} слів")
                    
                    c4, c5, c6 = st.columns(3)
                    c4.metric("Лексичне різноманіття (TTR)", f"{stats['ttr']:.1f}%")
                    c5.metric("Сер. довжина слова", f"{stats['avg_word_len']:.2f} симв.")
                    c6.metric("Щільність пунктуації", f"{stats['punct_density']:.1f}%")