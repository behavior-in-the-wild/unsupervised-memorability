import os 
import json
import re

os.environ["HF_HOME"] = ""

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
import torch 

def process_input(text): 
    return re.sub(r"<image>", "", text)

def get_content_list(text_input,image_list):
    content_list = []
    for image_path in image_list: 
        content_list.append({
            "type": "image", 
            "image": image_path
        })
    content_list.append({
        "type": "text",
        "text": text_input
    })
    return content_list

if __name__ == '__main__': 
    # default: Load the model on the available device(s)
    # model = Qwen2_5OmniForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-Omni-7B", torch_dtype=torch.bfloat16, device_map="auto")

    # # We recommend enabling flash_attention_2 for better acceleration and memory saving.
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-Omni-7B",
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="flash_attention_2",
    )
    processor = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")

    test_data_path = "add_test_data_path"
    output_path = "add_output_path"

    with open(test_data_path, "r") as data: 
        for line in data.readlines(): 
            curr_json = json.loads(line)

            input_text = curr_json["conversations"][0]["value"]
            gt = curr_json["conversations"][1]["value"]
            image_list = curr_json["image"]
            id = curr_json["id"]

            processed_input = process_input(input_text)
            content_list = get_content_list(processed_input, image_list)
            conversation = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": content_list,
                },
            ]
            # Preparation for inference
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(model.device).to(model.dtype)
            text_ids = model.generate(**inputs, use_audio_in_video=False, return_audio=False)
            generation = processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

            with open(output_path, "a") as outfile: 
                json.dump({
                    "id": id, 
                    "pred": generation,
                    "gt": gt
                }, outfile)
                outfile.write("\n")
        

