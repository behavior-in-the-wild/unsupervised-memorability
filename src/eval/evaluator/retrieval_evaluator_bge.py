import json
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

from FlagEmbedding import FlagModel

def embed_query(texts):
    if len(texts) == 0:
        raise ValueError("Input texts are empty after filtering.")
    print(f"Encoding the query texts!")
    model_id = "BAAI/bge-large-en-v1.5"
    model = FlagModel(model_id, 
                  # query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
                  use_fp16=True)
    q_embeddings = model.encode(texts)
    return q_embeddings

def embed_corpus(texts):
    if len(texts) == 0:
        raise ValueError("Input texts are empty after filtering.")
    print("Encoding the document texts!")
    model_id = "BAAI/bge-large-en-v1.5"
    model = FlagModel(model_id,
                    # query_instruction_for_retrieval="Represent this sentence for searching relevant passages:",
                  use_fp16=True)
    d_embeddings = model.encode(texts)
    return d_embeddings

def compute_similarity(queries, docs):
    # queries = F.normalize(queries, dim=1)
    # ground_truths = F.normalize(ground_truths, dim=1)
    similarity_matrix = queries @ docs.T  # (M x N)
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

def get_results(file_path, k, max_len=1500):
    results = []
    with open(file_path, "r") as f: 
        for line in f.readlines():
            results.append(json.loads(line))
    
    # results = results[:max_len]

    document_set = []
    query_set = []
    gt_id = []
    for entry in results: 
        document_set.append(entry["pred"])   
        query_set.append(entry["gt"])
        gt_id.append(entry["id"])

    cleaned_documents = []
    cleaned_query = []
    for d, q in zip(document_set, query_set): 
        if isinstance(d, list):
            d = " ".join(d)
        cleaned_documents.append(d)
        if isinstance(q, list):
            q = " ".join(q)
        cleaned_query.append(q)
    
    doc_embeddings = embed_corpus(cleaned_documents)
    query_embeddings = embed_query(cleaned_query)

    # doc_embeddings_norm = F.normalize(doc_embeddings, dim=1)
    # query_embeddings_norm = F.normalize(query_embeddings, dim=1)

    sims = compute_similarity(query_embeddings, doc_embeddings)

    # Top-k retrieval
    # this stores the indices of the top-k documents for each query
    # topk_values, topk_indices = similarity_scores.topk(k=k, dim=-1)
    topk_indices = np.argsort(-sims, axis=1)[:, :k]

    # retrieved_ids stores what top-k documents are chosen for each query, and what is the id for the chosen list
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
        print(f"Getting Results for QwenVL FFT:")
        get_results(qwen_trained_fft, k)
        print("----------------------------------------------")
        print("----------------------------------------------")
        print(f"Getting Results for QwenVL LoRA:")
        get_results(qwen_trained_lora, k)
        print("----------------------------------------------")
        