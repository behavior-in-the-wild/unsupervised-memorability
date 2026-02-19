import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os 
import gc
import time
import json
import random
from functools import partial
import itertools
from tqdm import tqdm
from PIL import Image
import argparse 
import numpy as np

os.environ["HF_HOME"] = ""

# import torch
# from torch.utils.data import Dataset
# from peft import PeftConfig, PeftModel, load_peft_weights

from rouge_score import rouge_scorer
import nltk
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('punkt_tab')
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from bert_score import score
# from comet import download_model, load_from_checkpoint

# model_path = download_model("Unbabel/wmt21-comet-mbr")
# comet_model = load_from_checkpoint(model_path)

gt_dict = {}
with open("/ocean/projects/iri180005p/sbhatta5/projects-src/memorability/task_data/lambda_gt.json", "r") as f: 
    data = f.read()
    gt_dict = json.loads(data)

def get_rouge(prediction, ground_truth):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(ground_truth, prediction)
    return rouge_scores["rouge1"].fmeasure, rouge_scores["rouge2"].fmeasure, rouge_scores["rougeL"].fmeasure

def get_bleu(prediction, ground_truth):
    BLEUscore = nltk.translate.bleu_score.sentence_bleu([ground_truth], prediction)
    return BLEUscore

def get_meteor(prediction, ground_truth):
    gt_tokenized = word_tokenize(ground_truth)
    pred_tokenized = word_tokenize(prediction)
    return meteor_score([gt_tokenized], pred_tokenized)

def get_bert_score(prediction, ground_truth):
    P, R, F1 = score(
        prediction,
        ground_truth,
        model_type="roberta-large",
        lang="en",
        rescale_with_baseline=False
    )
    return P.mean().item(), R.mean().item(), F1.mean().item()

# def get_comet_score(prediction, ground_truth): 
#     data = [{"mt": pred, "ref": gt} for pred, gt in zip(prediction, ground_truth)]
#     results = model.predict(data, batch_size=8, gpus=1)
#     avg_scores = np.mean(results["scores"])
#     return round(avg_scores, 3)

def get_metrics(file): 
    id_list = []
    gt_list = []
    pred_list = []
    with open(file, "r") as f: 
        for line in f.readlines(): 
            curr_json = json.loads(line)
            id = str(curr_json["id"])
            if id not in gt_dict: 
                print(f"ID not in GT List = {id}")
                continue

            gt_list.append(gt_dict[id])
            pred_list.append(curr_json["pred"])
            id_list.append(id)
    print(f"Total number of test samples = {len(gt_list)}")

    cleaned_pred = []
    cleaned_gt = []
    for pred, gt in zip(pred_list, gt_list): 
        if isinstance(gt, list):
            gt = " ".join(gt)

        if isinstance(pred, list):
            pred = " ".join(pred)
        
        cleaned_pred.append(pred)
        cleaned_gt.append(gt)

    bert_score_p, bert_score_r, bert_score_f = get_bert_score(cleaned_pred, cleaned_gt)
    # comet_score = get_comet_score(pred_list, gt_list)
    
    rouge_1_total, rouge_2_total, rouge_l_total, bleu_total, meteor_total = 0, 0, 0, 0, 0
    count = 0 
    for pred, gt in zip(cleaned_pred, cleaned_gt): 

        rouge_1, rouge_2, rouge_l = get_rouge(pred, gt)
        rouge_1_total += rouge_1
        rouge_2_total += rouge_2
        rouge_l_total += rouge_l
        
        bleu = get_bleu(pred, gt)
        bleu_total += bleu

        meteor = get_meteor(pred, gt)
        meteor_total += meteor

        count += 1
    
    print(f"Average BLEU Score = {round((bleu_total / count), 3)}")
    print(f"Average ROUGE-1 Score = {round((rouge_1_total / count), 3)}")
    print(f"Average ROUGE-2 Score = {round((rouge_2_total / count), 3)}")
    print(f"Average ROUGE-L Score = {round((rouge_l_total / count), 3)}")
    print(f"Average METEOR Score = {round((meteor_total / count), 3)}")
    # print(f"Average COMET Score = {comet_score}")
    print(f"Average BERTScore Precision = {round(bert_score_p, 3)}")
    print(f"Average BERTScore Recall = {round(bert_score_r, 3)}")
    print(f"Average BERTScore F1 = {round(bert_score_f, 3)}")

# # # InternVL Untrained
print("--------------------------------------------------------------------------")
print(f"Results for InternVL Untrained: ")
curr_filename = "../recall_generation/internvl_multi_image_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print("--------------------------------------------------------------------------")
print()

# Qwen VL 2.5 Untrained
print(f"Qwen VL 2.5 Untrained on LAMBDA: ")
curr_filename = "../recall_generation/qwen_vl_2_5_7b_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print()


print(f"Qwen Omni 2.5 Untrained on LAMBDA: ")
curr_filename = "../recall_generation/qwen_omni_7b_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print("--------------------------------------------------------------------------")
print()

# # Qwen VL 2 Untrained
print(f"Qwen VL 2 Untrained on LAMBDA: ")
curr_filename = "../recall_generation/qwen_vl_2_7b_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print()

# # Qwen 2.5 VL LoRA finetuned
print(f"Results on LAMBDA Dataset:")
print(f"Qwen VL 2,5 LoRA FineTuned: ")
curr_filename = "../recall_generation/outputs/qwen_vl_2_5_7b_trained_lora_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print()

print("--------------------------------------------------------------------------")
print(f"Results for GPT-4o Untrained: ")
curr_filename = "../recall_generation/test_gpt4o_output_lambda.jsonl"
print(f"File name = {curr_filename}")
get_metrics(curr_filename)
print("--------------------------------------------------------------------------")
print()