import os 
import json
os.environ["HF_HOME"] = ""

import numpy as np
from huggingface_hub import hf_hub_download
# from decord import VideoReader, cpu
from PIL import Image
import torch
from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor

def get_conversation(item): 
    prompt = item["conversations"][0]["value"]
    video_path = item["video_path"]

    conversation = [
        {
        "role": "system",
        "content": [
            {"type": "text", "text": "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."},
            ],
        },
        {

        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "video", "path": video_path},
            ],
        },
    ]

    return conversation

if __name__ == "__main__": 
    test_data_path = "add_test_data_path"
    output_path = "add_output_path"

    processor = LlavaNextVideoProcessor.from_pretrained("llava-hf/LLaVA-NeXT-Video-7B-hf")
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        "llava-hf/LLaVA-NeXT-Video-7B-hf", 
            torch_dtype=torch.float16, 
            attn_implementation="flash_attention_2",
            device_map="cuda"
        )
    
    with open(test_data_path, "r") as f: 
        for line in f.readlines(): 
            curr_json = json.loads(line)

            video_id = curr_json["id"]
            video_path = curr_json["video"]
            gt = curr_json["conversations"][1]["value"]

            conversation = get_conversation(curr_json)
            inputs = processor.apply_chat_template(conversation, num_frames=30, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True, return_tensors="pt")

            # Generate
            generate_ids = model.generate(**inputs, max_length=512)
            generation = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)

            with open(output_path, "a") as outfile: 
                json.dump({
                    "id": video_id,
                    "path": video_path, 
                    "pred": generation,
                    "gt": gt
                }, outfile)
                outfile.write("\n")