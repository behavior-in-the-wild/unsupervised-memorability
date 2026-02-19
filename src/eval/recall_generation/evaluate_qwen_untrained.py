import os 
import json
import re

os.environ["HF_HOME"] = ""

from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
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
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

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
            messages = [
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
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            generated_ids = model.generate(**inputs, max_new_tokens=512)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            with open(output_path, "a") as outfile: 
                json.dump({
                    "id": id, 
                    "pred": output_text,
                    "gt": gt
                }, outfile)
                outfile.write("\n")
        

