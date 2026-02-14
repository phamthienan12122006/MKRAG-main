import streamlit as st
import pickle
import torch
from transformers import AutoTokenizer, AutoModel, pipeline
import requests
from streamlit_lottie import st_lottie

st.set_page_config(page_title="MKRAG Quantum Medical", page_icon="⚡", layout="wide")

def load_lottieurl(url):
    r = requests.get(url); return r.json() if r.status_code == 200 else None

lottie_ai = load_lottieurl("https://lottie.host/8040d990-3449-4363-8991-628670868f02/Yk5G99v76I.json")

st.markdown("""
    <style>
    .main { background: #05070a; color: #ffffff; }
    .stTextInput input { background-color: #1a1c24 !important; color: #00d4ff !important; border: 1px solid #00d4ff !important; font-size: 20px !important; }
    .status-box { border-radius: 15px; padding: 20px; background: rgba(0, 212, 255, 0.05); border: 1px solid #00d4ff; margin-top: 20px; }
    .res-box { border-radius: 15px; padding: 20px; background: rgba(129, 140, 248, 0.1); border-left: 10px solid #818cf8; margin-top: 20px; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; letter-spacing: -1px; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_system():
    with open('medical_brain.pkl', 'rb') as f:
        data = pickle.load(f)
    tokenizer = AutoTokenizer.from_pretrained(data['model_name'])
    retriever = AutoModel.from_pretrained(data['model_name'])
    generator = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device_map="auto")
    return data, tokenizer, retriever, generator

col_t1, col_t2 = st.columns([1, 4])
with col_t1:
    if lottie_ai:
        st_lottie(lottie_ai, height=150)
    else:
        st.write("🤖") 
with col_t2:
    st.markdown("<h1 style='color: #00d4ff; font-size: 60px; margin-bottom:0;'>MKRAG QUANTUM</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #818cf8; font-size: 20px;'>Hệ thống AI Phân tích Y khoa Đa tầng</p>", unsafe_allow_html=True)

data, tk, model, gen = load_system()

query = st.text_input("HỎI TRỢ LÝ AI:", placeholder="Ví dụ: What is the medical use of Acarbose?")

if st.button("BẮT ĐẦU PHÂN TÍCH ⚡"):
    if query:
        with st.spinner("🔍 Đang quét cơ sở dữ liệu quốc gia..."):
            query_inputs = tk([query], return_tensors='pt')
            with torch.no_grad():
                query_emb = model(**query_inputs)[0].mean(dim=1)
            scores = torch.cosine_similarity(query_emb, data['embeddings'])
            best_idx = torch.argmax(scores).item()
            context = data['facts'][best_idx]

        with st.spinner("🤖 AI đang tổng hợp báo cáo..."):
            prompt = f"<|system|>\nYou are a high-tech medical expert. Answer strictly using the context provided.</s>\n<|user|>\nContext: {context}\nQuestion: {query}</s>\n<|assistant|>\n"
            response = gen(prompt, max_new_tokens=150)
            answer = response[0]['generated_text'].split("<|assistant|>")[-1].strip()

        tab1, tab2 = st.tabs(["📄 Báo cáo phân tích", "🌐 Nguồn dữ liệu"])
        with tab1:
            st.markdown(f'<div class="res-box"><h3>🔬 Kết luận của AI:</h3><p style="font-size: 20px;">{answer}</p></div>', unsafe_allow_html=True)
        with tab2:
            st.markdown(f'<div class="status-box"><h3>📍 Trích dẫn từ DrugBank:</h3><p>{context}</p></div>', unsafe_allow_html=True)
        
        st.balloons()
    else:
        st.warning("Vui lòng nhập tên thuốc!")