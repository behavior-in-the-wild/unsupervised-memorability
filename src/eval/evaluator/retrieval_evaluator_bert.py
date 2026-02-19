"""
Algorithm for the evaluation process: 

1. Embed all predicted query through bert 
2. Embed all gt query through bert
3. For each predicted query, match it with all possible ground truths 
4. Rank ground truths and calculate based on the IDs
5. Calculate final metric
"""
import json

from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

from FlagEmbedding import FlagModel

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

def embed(texts):
    if len(texts) == 0:
        raise ValueError("Input texts are empty after filtering.")
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
    return embeddings

def compute_similarity(queries, ground_truths):
    # queries = F.normalize(queries, dim=1)
    # ground_truths = F.normalize(ground_truths, dim=1)
    similarity_matrix = queries @ ground_truths.T  # (M x N)
    return similarity_matrix

def get_recall_at_k(retrieved_ids, true_match_ids): 
    recall_scores = []

    for retrieved, true_id in zip(retrieved_ids, true_match_ids):
        if true_id in retrieved:
            recall_scores.append(1)
        else:
            recall_scores.append(0)

    recall_at_k = sum(recall_scores) / len(recall_scores)
    print(f"Recall@k: {recall_at_k:.4f}")

def get_mrr(retrieved_ids, true_match_ids): 
    reciprocal_ranks = []

    for retrieved, true_id in zip(retrieved_ids, true_match_ids):
        if true_id in retrieved:
            rank = retrieved.index(true_id) + 1  # 1-based rank
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    print(f"MRR: {mrr:.4f}")    

# read each result file to calculate similarities
def get_results(file_path, k, max_len=1500):
    results = []
    with open(file_path, "r") as f: 
        for line in f.readlines():
            results.append(json.loads(line))

    query_text = []
    gt_text = []
    gt_id = []
    for entry in results: 
        query_text.append(entry["pred"])   
        gt_text.append(entry["gt"])
        gt_id.append(entry["id"])
    
    cleaned_query_text = []
    cleaned_gt_text = []
    for q, gt in zip(query_text, gt_text): 
        if isinstance(gt, list):
            gt = " ".join(gt)
        cleaned_gt_text.append(gt)
        if isinstance(q, list):
            q = " ".join(q)
        cleaned_query_text.append(q)
    
    query_embeddings = embed(cleaned_query_text)
    gt_embeddings = embed(cleaned_gt_text)

    query_embeddings = F.normalize(query_embeddings, dim=1)
    gt_embeddings = F.normalize(gt_embeddings, dim=1)

    similarity_scores = compute_similarity(query_embeddings, gt_embeddings)

    # Top-k retrieval
    topk_values, topk_indices = similarity_scores.topk(k=k, dim=-1)

    retrieved_ids = []
    for idx_list in topk_indices:
        retrieved = [gt_id[idx] for idx in idx_list]
        retrieved_ids.append(retrieved)  
    
    # calculate recall@k
    get_recall_at_k(retrieved_ids, gt_id)

    # get MRR
    get_mrr(retrieved_ids, gt_id)


if __name__ == '__main__': 

    qwen_trained_fft = "path_to_result"
    qwen_trained_lora = "path_to_result"

    for k in [1, 5, 10, 50, 100]: 
        print(f"k = {k}")
        print("----------------------------------------------")
        print(f"Getting Results for QwenVL Model Full Finetuned:")
        get_results(qwen_trained_fft, k)
        print("----------------------------------------------")
        print("----------------------------------------------")
        print(f"Getting Results for QwenVL Model LoRA Finetuned:")
        get_results(qwen_trained_lora, k)
        print("----------------------------------------------")
