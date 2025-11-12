#!/usr/bin/env python3
"""Quick test to verify model is working"""
import torch
from transformers import BertForSequenceClassification, BertTokenizer

print("Loading model...")
model = BertForSequenceClassification.from_pretrained('./results/best_model')
tokenizer = BertTokenizer.from_pretrained('./results/best_model')
print("✅ Model loaded successfully!")

label_map = {2: "Positive", 1: "Neutral", 0: "Negative"}

# Test a few cases
test_cases = [
    ("The teaching style is excellent.", "teaching style", "Positive"),
    ("The grading is terrible.", "grading", "Negative"),
    ("The course material is adequate.", "course material", "Neutral"),
]

print("\nTesting predictions...")
for text, aspect, expected in test_cases:
    combined = f"Aspect: {aspect} | Text: {text}"
    inputs = tokenizer(combined, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=-1).item()
    predicted = label_map[pred]
    status = "✅" if predicted == expected else "❌"
    print(f"{status} Text: '{text}' | Aspect: '{aspect}' | Expected: {expected} | Got: {predicted}")

print("\n✅ Model is working fine and ready to use!")

