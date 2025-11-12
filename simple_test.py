#!/usr/bin/env python3
"""
Simple test script for Multi-Domain Aspect-Based Sentiment Analysis
Tests the model with straightforward examples.
"""

import torch
from transformers import BertForSequenceClassification, BertTokenizer
import sys
import os

def load_model_and_tokenizer():
    model_path = './results/best_model'
    try:
        model = BertForSequenceClassification.from_pretrained(model_path)
        tokenizer = BertTokenizer.from_pretrained(model_path)
        return model, tokenizer
    except OSError:
        print(f"Error: Model or tokenizer not found at {model_path}")
        return None, None

def predict_sentiment(text, aspect, model, tokenizer, label_map):
    # Use the same format as training: Aspect first to emphasize it
    combined_text = f"Aspect: {aspect} | Text: {text}"
    inputs = tokenizer(
        combined_text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    prediction_idx = torch.argmax(logits, dim=-1).item()
    return label_map.get(prediction_idx, "Unknown")

def run_simple_tests():
    model, tokenizer = load_model_and_tokenizer()
    if model is None or tokenizer is None:
        return

    label_map = {2: "Positive", 1: "Neutral", 0: "Negative"}

    # Simple, clear test cases
    test_cases = [
        # Clear positive cases
        {"text": "The teaching style is excellent.", "aspect": "teaching style", "expected": "Positive"},
        {"text": "The professor is amazing.", "aspect": "professor", "expected": "Positive"},
        {"text": "The course material is comprehensive.", "aspect": "course material", "expected": "Positive"},
        
        # Clear negative cases
        {"text": "The teaching style is terrible.", "aspect": "teaching style", "expected": "Negative"},
        {"text": "The professor is awful.", "aspect": "professor", "expected": "Negative"},
        {"text": "The course material is confusing.", "aspect": "course material", "expected": "Negative"},
        
        # Clear neutral cases
        {"text": "The teaching style is okay.", "aspect": "teaching style", "expected": "Neutral"},
        {"text": "The professor is average.", "aspect": "professor", "expected": "Neutral"},
        {"text": "The course material is adequate.", "aspect": "course material", "expected": "Neutral"},
        
        # Simple conflicting cases
        {"text": "The teaching style is great but the grading is harsh.", "aspect": "teaching style", "expected": "Positive"},
        {"text": "The teaching style is great but the grading is harsh.", "aspect": "grading", "expected": "Negative"},
    ]

    print("Simple Aspect-Based Sentiment Analysis Testing")
    print("=" * 60)
    
    total_tests = 0
    passed_tests = 0
    
    for i, test_case in enumerate(test_cases, 1):
        text = test_case['text']
        aspect = test_case['aspect']
        expected = test_case['expected']
        predicted = predict_sentiment(text, aspect, model, tokenizer, label_map)
        
        status = "CORRECT" if predicted == expected else "INCORRECT"
        
        print(f"\nTest {i}:")
        print(f"Text: '{text}'")
        print(f"Aspect: '{aspect}'")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(f"Status: {status}")
        
        total_tests += 1
        if predicted == expected:
            passed_tests += 1
    
    print("\n" + "=" * 60)
    print(f"Simple Test Summary:")
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Accuracy: {(passed_tests/total_tests)*100:.1f}%")
    
    if passed_tests == total_tests:
        print("All simple tests passed!")
    else:
        print("Some simple tests failed.")

if __name__ == "__main__":
    run_simple_tests()


