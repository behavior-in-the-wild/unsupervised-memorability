import base64
from pathlib import Path
import os
import json
import re
import openai

def image_to_base64_data_uri(image_path):
    """
    Converts a local image to a base64 data URI string.
    Supports PNG and JPEG formats.
    """
    image_path = Path(image_path)
    mime_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"

    with open(image_path, "rb") as img_file:
        b64_encoded = base64.b64encode(img_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{b64_encoded}"

def get_formatted_prompt(text_input): 
    return re.sub(r"<image>", "", text_input)

def get_formatted_input(image_dir, item): 
    image_list = item["image"]
    prompt = get_formatted_prompt(item["conversations"][0]["value"])
    content = []

    for image_path in image_list: 
        full_path = os.path.join(image_dir, image_path.split("/")[9], image_path.split("/")[10]) # check if this fits the correct path for the images 
        base64_image = image_to_base64_data_uri(full_path)
        content.append(
            {"type": "image_url", 
            "image_url": 
                {"url": base64_image}
            }
        )
    
    content.append({
        "type": "text", 
        "text": prompt
    })
    messages=[
        {
            "role": "user",
            "content": content
        }
    ]
    return messages


if __name__ == "__main__": 
    image_dir = "" # add parent image directory path

    test_data_path = "" # add path to the jsonl file that stores the test data entries
    output_path = "./gpt_untrained.jsonl"

    with open(test_data_path, "r") as f: 
        for line in f.readlines(): 
            curr_json = json.loads(line)

            id = curr_json["id"]
            gt = curr_json["conversations"][1]["value"]

            formatted_input = get_formatted_input(image_dir, curr_json)
            
            response = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=formatted_input
            )

            with open(output_path, "a") as outfile:
                json.dump({
                    "id": id,
                    "pred": response.choices[0].message["content"], 
                    "gt": gt
                }, outfile)
                outfile.write("\n")
            
