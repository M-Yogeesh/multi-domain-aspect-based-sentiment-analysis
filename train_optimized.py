#!/usr/bin/env python3
"""
Optimized Training Script for Multi-Domain Aspect-Based Sentiment Analysis
Uses GPU for fast training with improved aspect-focused format.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import (
    BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments,
    EarlyStoppingCallback
)
import torch
import os
import json
from datetime import datetime

# Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

def load_and_combine_data():
    """Load and combine data from all domains"""
    print("Loading multi-domain data...")
    
    df_education = pd.read_csv('data/education.csv')
    df_finance = pd.read_csv('data/finance.csv')
    df_technology = pd.read_csv('data/technology.csv')
    df_healthcare = pd.read_csv('data/healthcare.csv')
    df_retail = pd.read_csv('data/retail.csv')

    df_combined = pd.concat([df_education, df_finance, df_technology, df_healthcare, df_retail], ignore_index=True)

    sentiment_map = {"Positive": 2, "Neutral": 1, "Negative": 0}
    df_combined['label'] = df_combined['sentiment'].map(sentiment_map)
    df_combined.dropna(subset=['label'], inplace=True)
    df_combined['label'] = df_combined['label'].astype(int)
    
    print(f"Total samples: {len(df_combined)}")
    print(f"Sentiment distribution:\n{df_combined['sentiment'].value_counts()}")
    
    return df_combined

def create_enhanced_synthetic_dataset(df):
    """Create enhanced synthetic dataset with extensive examples for 90%+ accuracy"""
    print("Creating enhanced synthetic dataset with failure-pattern examples...")
    
    synthetic_examples = [
        # CRITICAL: Positive-first conflicting aspects (main failure pattern)
        {"text": "The teaching style is great, but the grading is harsh.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is great, but the grading is harsh.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching style is excellent, but the grading is harsh.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is excellent, but the grading is harsh.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching style is wonderful, but the grading is terrible.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is wonderful, but the grading is terrible.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching style is outstanding, but the grading is unfair.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is outstanding, but the grading is unfair.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching style is engaging, but the grading is confusing.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is engaging, but the grading is confusing.", "aspect": "grading", "sentiment": "Negative"},
        
        # More positive-first patterns
        {"text": "The course material is excellent, but the feedback is unhelpful.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The course material is excellent, but the feedback is unhelpful.", "aspect": "feedback", "sentiment": "Negative"},
        {"text": "The course material is comprehensive, but the assignments are too difficult.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The course material is comprehensive, but the assignments are too difficult.", "aspect": "assignments", "sentiment": "Negative"},
        {"text": "The treatment is effective, but the side effects are severe.", "aspect": "treatment", "sentiment": "Positive"},
        {"text": "The treatment is effective, but the side effects are severe.", "aspect": "side effects", "sentiment": "Negative"},
        {"text": "The product quality is excellent, but the customer service is poor.", "aspect": "product quality", "sentiment": "Positive"},
        {"text": "The product quality is excellent, but the customer service is poor.", "aspect": "customer service", "sentiment": "Negative"},
        
        # CRITICAL: Neutral sentiment detection (major failure pattern)
        {"text": "The teaching style is okay, but the course material is excellent.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is okay, but the course material is excellent.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The teaching style is okay.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is adequate.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is average.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is standard.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is different from what I expected.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is neither good nor bad.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The grading is fair.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The grading is reasonable.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The grading is okay.", "aspect": "grading", "sentiment": "Neutral"},
        {"text": "The grading is adequate.", "aspect": "grading", "sentiment": "Neutral"},
        {"text": "The assignments are challenging.", "aspect": "assignments", "sentiment": "Neutral"},
        {"text": "The assignments are reasonable.", "aspect": "assignments", "sentiment": "Neutral"},
        {"text": "The assignments are moderate.", "aspect": "assignments", "sentiment": "Neutral"},
        
        # Positive with "fair" and "reasonable"
        {"text": "The teaching style is not good, but the grading is fair.", "aspect": "teaching style", "sentiment": "Negative"},
        {"text": "The teaching style is not good, but the grading is fair.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The grading is fair and transparent.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The grading is fair.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The grading is reasonable and fair.", "aspect": "grading", "sentiment": "Positive"},
        
        # Complex sentences with multiple aspects
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "assignments", "sentiment": "Neutral"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "assignments", "sentiment": "Negative"},
        
        # Standard conflicting aspects - Education
        {"text": "The teaching style is excellent and engaging, but the grading system is too harsh and unfair.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is excellent and engaging, but the grading system is too harsh and unfair.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The professor is excellent but the assignments are terrible.", "aspect": "professor", "sentiment": "Positive"},
        {"text": "The professor is excellent but the assignments are terrible.", "aspect": "assignments", "sentiment": "Negative"},
        {"text": "The lectures are engaging but the grading is unfair.", "aspect": "lectures", "sentiment": "Positive"},
        {"text": "The lectures are engaging but the grading is unfair.", "aspect": "grading", "sentiment": "Negative"},
        
        # Conflicting aspects - Finance
        {"text": "The earnings report shows strong growth but market volatility is concerning.", "aspect": "earnings", "sentiment": "Positive"},
        {"text": "The earnings report shows strong growth but market volatility is concerning.", "aspect": "market volatility", "sentiment": "Negative"},
        {"text": "The revenue is strong but the market volatility is high.", "aspect": "revenue", "sentiment": "Positive"},
        {"text": "The revenue is strong but the market volatility is high.", "aspect": "market volatility", "sentiment": "Negative"},
        
        # Conflicting aspects - Technology
        {"text": "The user interface is intuitive but the performance is slow.", "aspect": "user interface", "sentiment": "Positive"},
        {"text": "The user interface is intuitive but the performance is slow.", "aspect": "performance", "sentiment": "Negative"},
        {"text": "The features are great but the performance is terrible.", "aspect": "features", "sentiment": "Positive"},
        {"text": "The features are great but the performance is terrible.", "aspect": "performance", "sentiment": "Negative"},
        
        # Conflicting aspects - Healthcare
        {"text": "The treatment is effective but the side effects are severe.", "aspect": "treatment", "sentiment": "Positive"},
        {"text": "The treatment is effective but the side effects are severe.", "aspect": "side effects", "sentiment": "Negative"},
        {"text": "The medication is helpful but the side effects are bad.", "aspect": "medication", "sentiment": "Positive"},
        {"text": "The medication is helpful but the side effects are bad.", "aspect": "side effects", "sentiment": "Negative"},
        
        # Conflicting aspects - Retail
        {"text": "The product quality is excellent but the customer service is poor.", "aspect": "product quality", "sentiment": "Positive"},
        {"text": "The product quality is excellent but the customer service is poor.", "aspect": "customer service", "sentiment": "Negative"},
        {"text": "The pricing is good but the delivery is slow.", "aspect": "pricing", "sentiment": "Positive"},
        {"text": "The pricing is good but the delivery is slow.", "aspect": "delivery", "sentiment": "Negative"},
        
        # Single aspect examples for balance
        {"text": "The teaching style is outstanding.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The grading system is unfair.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching style is adequate.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The earnings are stable.", "aspect": "earnings", "sentiment": "Neutral"},
        {"text": "The user interface is functional.", "aspect": "user interface", "sentiment": "Neutral"},
        {"text": "The course material is comprehensive.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The feedback is helpful.", "aspect": "feedback", "sentiment": "Positive"},
        {"text": "The assignments are difficult.", "aspect": "assignments", "sentiment": "Negative"},
    ]
    
    synthetic_df = pd.DataFrame(synthetic_examples)
    synthetic_df['label'] = synthetic_df['sentiment'].map({"Positive": 2, "Neutral": 1, "Negative": 0})
    
    df_enhanced = pd.concat([df, synthetic_df], ignore_index=True)
    
    print(f"Enhanced dataset created. Total samples: {len(df_enhanced)}")
    return df_enhanced

def preprocess_data(df, tokenizer):
    """Preprocess data with aspect-first format"""
    print("Preprocessing data...")
    
    train_df, eval_df = train_test_split(
        df, 
        test_size=0.15, 
        random_state=42, 
        stratify=df['label']
    )

    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)

    def tokenize_function(examples):
        """Tokenize with aspect-first format for better focus"""
        combined_texts = []
        for text, aspect in zip(examples['text'], examples['aspect']):
            text = str(text).strip()
            aspect = str(aspect).strip()
            # Aspect first to emphasize it - helps with conflicting aspects
            combined_text = f"Aspect: {aspect} | Text: {text}"
            combined_texts.append(combined_text)
        
        return tokenizer(
            combined_texts, 
            truncation=True, 
            padding='max_length', 
            max_length=256,
            return_tensors=None
        )

    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_eval_dataset = eval_dataset.map(tokenize_function, batched=True)

    tokenized_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    tokenized_eval_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    
    print(f"Data preprocessed. Train: {len(tokenized_train_dataset)}, Eval: {len(tokenized_eval_dataset)}")
    return tokenized_train_dataset, tokenized_eval_dataset

def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    """Main training function"""
    print("=" * 60)
    print("Optimized Training for Aspect-Based Sentiment Analysis")
    print("=" * 60)
    
    MODEL_NAME = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    # Load and preprocess data
    df = load_and_combine_data()
    df_enhanced = create_enhanced_synthetic_dataset(df)
    train_dataset, eval_dataset = preprocess_data(df_enhanced, tokenizer)

    # Load model
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    # Optimized training arguments for GPU with memory efficiency
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=15,  # More epochs for better learning
        per_device_train_batch_size=8 if device == "cuda" else 4,  # Reduced batch size for memory
        per_device_eval_batch_size=16 if device == "cuda" else 8,
        gradient_accumulation_steps=2,  # Accumulate gradients to simulate larger batch
        warmup_steps=200,
        weight_decay=0.01,
        learning_rate=2e-5,  # Standard learning rate
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        load_best_model_at_end=True,
        save_total_limit=2,
        seed=42,
        fp16=device == "cuda",  # Use mixed precision on GPU
        dataloader_num_workers=2,  # Reduced workers for memory
        remove_unused_columns=False,
        report_to=[],  # Disable wandb for faster training
        metric_for_best_model="accuracy",
        greater_is_better=True,
    )

    # Create trainer with early stopping
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    print("\nStarting training...")
    print(f"Device: {device}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")
    print("-" * 60)
    
    # Train the model
    trainer.train()
    
    print("\nTraining completed!")
    
    # Final evaluation
    print("\nFinal Evaluation:")
    eval_results = trainer.evaluate()
    print(f"Accuracy: {eval_results['eval_accuracy']:.4f} ({eval_results['eval_accuracy']*100:.2f}%)")
    print(f"F1-Score: {eval_results['eval_f1']:.4f}")
    
    # Save the best model
    trainer.save_model('./results/best_model')
    tokenizer.save_pretrained('./results/best_model')
    
    # Save training info
    training_info = {
        'final_accuracy': eval_results['eval_accuracy'],
        'final_f1': eval_results['eval_f1'],
        'training_date': datetime.now().isoformat(),
        'model_name': MODEL_NAME,
        'device': device,
        'total_samples': len(df_enhanced),
        'train_samples': len(train_dataset),
        'eval_samples': len(eval_dataset)
    }
    
    os.makedirs('./results', exist_ok=True)
    with open('./results/training_info.json', 'w') as f:
        json.dump(training_info, f, indent=2)
    
    print(f"\nModel saved to ./results/best_model")
    print(f"Training info saved to ./results/training_info.json")
    
    return trainer, eval_results

if __name__ == "__main__":
    main()

