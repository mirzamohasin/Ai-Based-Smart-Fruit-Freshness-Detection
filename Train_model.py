"""
CODE 1 - TRAINING / SETUP  (NO DATASET NEEDED)

CLIP is a zero-shot model, so there are no images to train on.
This script "trains" the classifier head from TEXT only:

  1. Downloads the CLIP model (first run only)
  2. Builds a text embedding for every fruit / vegetable using several
     prompt templates (prompt ensembling = better accuracy than one prompt)
  3. Saves everything to model/clip_labels.pt

main.py then loads this file, so it starts fast and does not have to
re-encode 80+ labels on every capture.

Run once (and again whenever you add/remove items in main.py):
    python train_model.py

Install:
    pip install transformers torch pillow opencv-python pyserial
"""

import os

import torch
from transformers import CLIPModel, CLIPProcessor

import main as app   # single source of truth for the food list

NUTRITION = app.NUTRITION
NON_FOOD_LABELS = getattr(
    app, "NON_FOOD_LABELS",
    ["empty background", "a human hand", "an empty table", "a blank wall"],
)

MODEL_NAME = "openai/clip-vit-base-patch32"
OUT_PATH = "model/clip_labels.pt"

# Several phrasings per food -> averaged into one embedding
FOOD_TEMPLATES = [
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of fresh {}.",
    "a photo of a {} on a table.",
    "a photo of a {} held in a hand.",
    "a picture of a {}.",
    "a high quality photo of a {}.",
]
NON_FOOD_TEMPLATES = ["a photo of {}."]


def to_tensor(out):
    """Works with both old and new transformers return types."""
    return out if torch.is_tensor(out) else out.pooler_output


def encode_label(model, processor, label, templates, device):
    prompts = [t.format(label) for t in templates]
    inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        feats = to_tensor(model.get_text_features(**inputs))
    feats = feats / feats.norm(dim=-1, keepdim=True)
    mean = feats.mean(dim=0)
    return mean / mean.norm()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_NAME} on {device} ... (first run downloads it)")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    food_labels = list(NUTRITION.keys())
    labels = food_labels + NON_FOOD_LABELS

    print(f"Encoding {len(food_labels)} food labels + {len(NON_FOOD_LABELS)} non-food labels ...")
    embeddings = []
    for label in food_labels:
        embeddings.append(encode_label(model, processor, label, FOOD_TEMPLATES, device))
    for label in NON_FOOD_LABELS:
        embeddings.append(encode_label(model, processor, label, NON_FOOD_TEMPLATES, device))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    torch.save({
        "model_name": MODEL_NAME,
        "labels": labels,
        "text_embeddings": torch.stack(embeddings).cpu(),
        "logit_scale": model.logit_scale.exp().item(),
    }, OUT_PATH)

    print(f"\nSaved {len(labels)} label embeddings to {OUT_PATH}")
    print("Now run main.py")


if __name__ == "__main__":
    main()
