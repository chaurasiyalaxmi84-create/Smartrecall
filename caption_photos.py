import os, json
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

folder = "photos"
files = [f for f in os.listdir(folder)
         if f.lower().endswith((".jpg", ".jpeg", ".png"))]

captions = {}
for i, name in enumerate(files):
    image = Image.open(os.path.join(folder, name)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=30,no_repeat_ngram_size=2)
    caption = processor.decode(out[0], skip_special_tokens=True)
    captions[name] = caption
    print(f"{i+1}/{len(files)} {name}: {caption}")

json.dump(captions, open("captions.json", "w"), indent=2)
print("Captions saved!")