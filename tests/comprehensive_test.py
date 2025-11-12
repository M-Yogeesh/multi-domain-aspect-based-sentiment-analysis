import torch
from transformers import BertForSequenceClassification, BertTokenizer
import pandas as pd
import numpy as np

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

def run_comprehensive_tests():
    model, tokenizer = load_model_and_tokenizer()
    if model is None or tokenizer is None:
        return

    label_map = {2: "Positive", 1: "Neutral", 0: "Negative"}

    # Comprehensive test cases covering all possible scenarios
    test_cases = [
        # Original problematic case
        {
            "text": "The teaching style is great, but the grading is harsh.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Positive"},
                {"aspect": "grading", "expected": "Negative"}
            ]
        },
        
        # Conflicting aspects in same sentence
        {
            "text": "The professor is excellent but the assignments are terrible.",
            "aspects": [
                {"aspect": "professor", "expected": "Positive"},
                {"aspect": "assignments", "expected": "Negative"}
            ]
        },
        
        # Multiple positive aspects
        {
            "text": "The course material is comprehensive and the feedback is helpful.",
            "aspects": [
                {"aspect": "course material", "expected": "Positive"},
                {"aspect": "feedback", "expected": "Positive"}
            ]
        },
        
        # Multiple negative aspects
        {
            "text": "The lectures are boring and the grading is unfair.",
            "aspects": [
                {"aspect": "lectures", "expected": "Negative"},
                {"aspect": "grading", "expected": "Negative"}
            ]
        },
        
        # Mixed with neutral
        {
            "text": "The teaching style is okay, but the course material is excellent.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Neutral"},
                {"aspect": "course material", "expected": "Positive"}
            ]
        },
        
        # Single aspect sentences
        {
            "text": "The professor is amazing.",
            "aspects": [
                {"aspect": "professor", "expected": "Positive"}
            ]
        },
        
        {
            "text": "The assignments are too difficult.",
            "aspects": [
                {"aspect": "assignments", "expected": "Negative"}
            ]
        },
        
        {
            "text": "The course material is adequate.",
            "aspects": [
                {"aspect": "course material", "expected": "Neutral"}
            ]
        },
        
        # Complex sentences with multiple clauses
        {
            "text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Positive"},
                {"aspect": "grading", "expected": "Negative"},
                {"aspect": "assignments", "expected": "Neutral"}
            ]
        },
        
        # Edge cases with different aspect names
        {
            "text": "The instructor's method is clear but the homework is excessive.",
            "aspects": [
                {"aspect": "teaching method", "expected": "Positive"},
                {"aspect": "homework", "expected": "Negative"}
            ]
        },
        
        # Finance domain examples
        {
            "text": "The earnings report shows strong growth but the market volatility is concerning.",
            "aspects": [
                {"aspect": "earnings", "expected": "Positive"},
                {"aspect": "market volatility", "expected": "Negative"}
            ]
        },
        
        # Technology domain examples
        {
            "text": "The user interface is intuitive but the performance is slow.",
            "aspects": [
                {"aspect": "user interface", "expected": "Positive"},
                {"aspect": "performance", "expected": "Negative"}
            ]
        },
        
        # Healthcare domain examples
        {
            "text": "The treatment is effective but the side effects are severe.",
            "aspects": [
                {"aspect": "treatment", "expected": "Positive"},
                {"aspect": "side effects", "expected": "Negative"}
            ]
        },
        
        # Retail domain examples
        {
            "text": "The product quality is excellent but the customer service is poor.",
            "aspects": [
                {"aspect": "product quality", "expected": "Positive"},
                {"aspect": "customer service", "expected": "Negative"}
            ]
        },
        
        # Negation cases
        {
            "text": "The teaching style is not good, but the grading is fair.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Negative"},
                {"aspect": "grading", "expected": "Positive"}
            ]
        },
        
        # Comparative cases
        {
            "text": "The course material is better than expected, but the professor is worse than previous ones.",
            "aspects": [
                {"aspect": "course material", "expected": "Positive"},
                {"aspect": "professor", "expected": "Negative"}
            ]
        },
        
        # Ambiguous cases that should be neutral
        {
            "text": "The teaching style is different from what I expected.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Neutral"}
            ]
        },
        
        # Very long sentences
        {
            "text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.",
            "aspects": [
                {"aspect": "teaching style", "expected": "Positive"},
                {"aspect": "course material", "expected": "Positive"},
                {"aspect": "grading", "expected": "Negative"},
                {"aspect": "assignments", "expected": "Negative"}
            ]
        }
    ]

    print("Comprehensive Aspect-Based Sentiment Analysis Testing")
    print("=" * 80)
    
    total_tests = 0
    passed_tests = 0
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print(f"Text: '{test_case['text']}'")
        
        for aspect_data in test_case['aspects']:
            aspect = aspect_data['aspect']
            expected_sentiment = aspect_data['expected']
            predicted_sentiment = predict_sentiment(test_case['text'], aspect, model, tokenizer, label_map)
            
            total_tests += 1
            status = "CORRECT" if predicted_sentiment == expected_sentiment else "INCORRECT"
            if predicted_sentiment == expected_sentiment:
                passed_tests += 1
            
            print(f"  Aspect: '{aspect}'")
            print(f"  Expected: {expected_sentiment}")
            print(f"  Predicted: {predicted_sentiment}")
            print(f"  Status: {status}")
    
    print("\n" + "=" * 80)
    print(f"Test Summary:")
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Accuracy: {(passed_tests/total_tests)*100:.1f}%")
    
    if passed_tests == total_tests:
        print("All tests passed! Model is ready for evaluation!")
    else:
        print("Some tests failed. Model needs improvement.")

if __name__ == "__main__":
    run_comprehensive_tests()
