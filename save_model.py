import json
import pickle
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm 

NAME_PATH = './MKRAG-main/data/ddb/ddb_names.json'
RELA_PATH = './MKRAG-main/data/ddb/ddb_relas.json'
MODEL_NAME = "facebook/contriever-msmarco"

def save_brain():
    print("--- ĐANG KẾT NỐI TOÀN BỘ DỮ LIỆU DRUGBANK ---")
    with open(NAME_PATH, 'r', encoding='utf-8') as f:
        names = json.load(f)
    with open(RELA_PATH, 'r', encoding='utf-8') as f:
        relas = json.load(f)

    id_to_name = {v[0]: k for k, v in names.items() if v[1] == "1"}
    merged_relations = [
        'belongs to the category of', 'is a category', 'may cause', 'is a subtype of',
        'is a risk factor of', 'is associated with', 'may contraindicate', 'interacts with',
        'belongs to the drug family of', 'belongs to drug super-family', 'is a vector for',
        'may be allelic with', 'see also', 'is an ingredient of', 'may treat'
    ]
    relas_dict = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 5, "10": 6, "12": 7, "16": 8, "17": 9, "18": 10, "20": 11, "26": 12, "30": 13, "233": 14}

    full_facts = []
    for key, val in relas.items():
        head = id_to_name.get(val[0])
        tail = id_to_name.get(val[1])
        rel_idx = relas_dict.get(str(val[2]))
        if head and tail and rel_idx is not None:
            full_facts.append(f"{head} {merged_relations[rel_idx]} {tail}.")

    full_facts = list(set(full_facts)) 
    print(f"Tổng cộng có {len(full_facts)} kiến thức y khoa.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    all_embeddings = []
    batch_size = 32 
    print("Đang mã hóa bộ não (Vui lòng đợi xíu)...")
    for i in tqdm(range(0, len(full_facts), batch_size)):
        batch = full_facts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            outputs = model(**inputs)
        embeddings = outputs[0].sum(dim=1) / inputs['attention_mask'].sum(dim=1)[..., None]
        all_embeddings.append(embeddings)

    final_embeddings = torch.cat(all_embeddings, dim=0)

    data = {"facts": full_facts, "embeddings": final_embeddings, "model_name": MODEL_NAME}
    with open('medical_brain.pkl', 'wb') as f:
        pickle.dump(data, f)
    print("--- CHÚC MỪNG! BỘ NÃO KHỔNG LỒ ĐÃ SẴN SÀNG ---")

if __name__ == "__main__":
    save_brain()