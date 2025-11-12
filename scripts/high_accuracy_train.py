#!/usr/bin/env python3
"""
High-Accuracy Training Script for Multi-Domain Aspect-Based Sentiment Analysis
Optimized to achieve 95%+ accuracy through advanced techniques.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from datasets import Dataset
from transformers import (
    BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments,
    EarlyStoppingCallback, AutoTokenizer, AutoModelForSequenceClassification
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import json
from datetime import datetime

class HighAccuracyTrainer:
    """Advanced trainer optimized for 95%+ accuracy"""
    
    def __init__(self):
        self.best_accuracy = 0.0
        self.training_history = []
        
    def load_and_combine_data(self):
        """Load and combine data from all domains with quality checks"""
        print("Loading multi-domain data...")
        
        # Load datasets from specified domains
        df_education = pd.read_csv('data/education.csv')
        df_finance = pd.read_csv('data/finance.csv')
        df_technology = pd.read_csv('data/technology.csv')
        df_healthcare = pd.read_csv('data/healthcare.csv')
        df_retail = pd.read_csv('data/retail.csv')

        # Combine for multi-domain training
        df_combined = pd.concat([df_education, df_finance, df_technology, df_healthcare, df_retail], ignore_index=True)

        # Map sentiment labels to integers
        sentiment_map = {"Positive": 2, "Neutral": 1, "Negative": 0}
        df_combined['label'] = df_combined['sentiment'].map(sentiment_map)
        
        # Drop rows where label might be missing
        df_combined.dropna(subset=['label'], inplace=True)
        df_combined['label'] = df_combined['label'].astype(int)
        
        # Quality checks
        print(f"Data loaded successfully. Total samples: {len(df_combined)}")
        print(f"Sentiment distribution:")
        print(df_combined['sentiment'].value_counts())
        
        return df_combined

    def create_high_quality_synthetic_dataset(self, df):
        """Create high-quality synthetic dataset with balanced examples"""
        print("Creating high-quality synthetic dataset...")
        
        synthetic_examples = []
        
        # High-quality conflicting aspect examples - expanded with more variations
        conflicting_examples = [
            # Education domain - high quality examples with more variations
            {"text": "The teaching style is excellent and engaging, but the grading system is too harsh and unfair.", "aspect": "teaching style", "sentiment": "Positive"},
            {"text": "The teaching style is excellent and engaging, but the grading system is too harsh and unfair.", "aspect": "grading", "sentiment": "Negative"},
            {"text": "The teaching style is great, but the grading is harsh.", "aspect": "teaching style", "sentiment": "Positive"},
            {"text": "The teaching style is great, but the grading is harsh.", "aspect": "grading", "sentiment": "Negative"},
            {"text": "The teaching style is wonderful, but the grading is terrible.", "aspect": "teaching style", "sentiment": "Positive"},
            {"text": "The teaching style is wonderful, but the grading is terrible.", "aspect": "grading", "sentiment": "Negative"},
            {"text": "The professor is knowledgeable and helpful, but the course material is outdated and confusing.", "aspect": "professor", "sentiment": "Positive"},
            {"text": "The professor is knowledgeable and helpful, but the course material is outdated and confusing.", "aspect": "course material", "sentiment": "Negative"},
            {"text": "The professor is excellent but the assignments are terrible.", "aspect": "professor", "sentiment": "Positive"},
            {"text": "The professor is excellent but the assignments are terrible.", "aspect": "assignments", "sentiment": "Negative"},
            {"text": "The lectures are informative and well-structured, but the assignments are too difficult and time-consuming.", "aspect": "lectures", "sentiment": "Positive"},
            {"text": "The lectures are informative and well-structured, but the assignments are too difficult and time-consuming.", "aspect": "assignments", "sentiment": "Negative"},
            {"text": "The lectures are engaging but the grading is unfair.", "aspect": "lectures", "sentiment": "Positive"},
            {"text": "The lectures are engaging but the grading is unfair.", "aspect": "grading", "sentiment": "Negative"},
            {"text": "The course material is comprehensive but the feedback is unhelpful.", "aspect": "course material", "sentiment": "Positive"},
            {"text": "The course material is comprehensive but the feedback is unhelpful.", "aspect": "feedback", "sentiment": "Negative"},
            
            # Finance domain - high quality examples with more variations
            {"text": "The earnings report shows strong growth and positive trends, but market volatility is concerning and unpredictable.", "aspect": "earnings", "sentiment": "Positive"},
            {"text": "The earnings report shows strong growth and positive trends, but market volatility is concerning and unpredictable.", "aspect": "market volatility", "sentiment": "Negative"},
            {"text": "The earnings report shows strong growth but market volatility is concerning.", "aspect": "earnings", "sentiment": "Positive"},
            {"text": "The earnings report shows strong growth but market volatility is concerning.", "aspect": "market volatility", "sentiment": "Negative"},
            {"text": "The revenue growth is impressive and consistent, but the profit margins are declining and worrisome.", "aspect": "revenue", "sentiment": "Positive"},
            {"text": "The revenue growth is impressive and consistent, but the profit margins are declining and worrisome.", "aspect": "profit margins", "sentiment": "Negative"},
            {"text": "The revenue is strong but the market volatility is high.", "aspect": "revenue", "sentiment": "Positive"},
            {"text": "The revenue is strong but the market volatility is high.", "aspect": "market volatility", "sentiment": "Negative"},
            
            # Technology domain - high quality examples with more variations
            {"text": "The user interface is intuitive and user-friendly, but the performance is slow and frustrating.", "aspect": "user interface", "sentiment": "Positive"},
            {"text": "The user interface is intuitive and user-friendly, but the performance is slow and frustrating.", "aspect": "performance", "sentiment": "Negative"},
            {"text": "The user interface is intuitive but the performance is slow.", "aspect": "user interface", "sentiment": "Positive"},
            {"text": "The user interface is intuitive but the performance is slow.", "aspect": "performance", "sentiment": "Negative"},
            {"text": "The software features are comprehensive and useful, but the customer support is poor and unresponsive.", "aspect": "features", "sentiment": "Positive"},
            {"text": "The software features are comprehensive and useful, but the customer support is poor and unresponsive.", "aspect": "customer support", "sentiment": "Negative"},
            {"text": "The features are great but the performance is terrible.", "aspect": "features", "sentiment": "Positive"},
            {"text": "The features are great but the performance is terrible.", "aspect": "performance", "sentiment": "Negative"},
            
            # Healthcare domain - high quality examples with more variations
            {"text": "The treatment is effective and successful, but the side effects are severe and concerning.", "aspect": "treatment", "sentiment": "Positive"},
            {"text": "The treatment is effective and successful, but the side effects are severe and concerning.", "aspect": "side effects", "sentiment": "Negative"},
            {"text": "The treatment is effective but the side effects are severe.", "aspect": "treatment", "sentiment": "Positive"},
            {"text": "The treatment is effective but the side effects are severe.", "aspect": "side effects", "sentiment": "Negative"},
            {"text": "The medication is helpful and beneficial, but the cost is expensive and unaffordable.", "aspect": "medication", "sentiment": "Positive"},
            {"text": "The medication is helpful and beneficial, but the cost is expensive and unaffordable.", "aspect": "cost", "sentiment": "Negative"},
            {"text": "The medication is helpful but the side effects are bad.", "aspect": "medication", "sentiment": "Positive"},
            {"text": "The medication is helpful but the side effects are bad.", "aspect": "side effects", "sentiment": "Negative"},
            
            # Retail domain - high quality examples with more variations
            {"text": "The product quality is excellent and durable, but the customer service is poor and unhelpful.", "aspect": "product quality", "sentiment": "Positive"},
            {"text": "The product quality is excellent and durable, but the customer service is poor and unhelpful.", "aspect": "customer service", "sentiment": "Negative"},
            {"text": "The product quality is excellent but the customer service is poor.", "aspect": "product quality", "sentiment": "Positive"},
            {"text": "The product quality is excellent but the customer service is poor.", "aspect": "customer service", "sentiment": "Negative"},
            {"text": "The pricing is reasonable and competitive, but the delivery is slow and unreliable.", "aspect": "pricing", "sentiment": "Positive"},
            {"text": "The pricing is reasonable and competitive, but the delivery is slow and unreliable.", "aspect": "delivery", "sentiment": "Negative"},
            {"text": "The pricing is good but the delivery is slow.", "aspect": "pricing", "sentiment": "Positive"},
            {"text": "The pricing is good but the delivery is slow.", "aspect": "delivery", "sentiment": "Negative"},
        ]
        
        # Add balanced neutral examples
        neutral_examples = [
            {"text": "The teaching style is adequate and standard.", "aspect": "teaching style", "sentiment": "Neutral"},
            {"text": "The grading system is reasonable and fair.", "aspect": "grading", "sentiment": "Neutral"},
            {"text": "The course material is standard and acceptable.", "aspect": "course material", "sentiment": "Neutral"},
            {"text": "The professor is average and competent.", "aspect": "professor", "sentiment": "Neutral"},
            {"text": "The earnings are stable and consistent.", "aspect": "earnings", "sentiment": "Neutral"},
            {"text": "The market performance is moderate and steady.", "aspect": "market performance", "sentiment": "Neutral"},
            {"text": "The user interface is functional and basic.", "aspect": "user interface", "sentiment": "Neutral"},
            {"text": "The software performance is adequate and acceptable.", "aspect": "performance", "sentiment": "Neutral"},
            {"text": "The treatment is standard and conventional.", "aspect": "treatment", "sentiment": "Neutral"},
            {"text": "The medication is effective and reliable.", "aspect": "medication", "sentiment": "Neutral"},
            {"text": "The product quality is good and satisfactory.", "aspect": "product quality", "sentiment": "Neutral"},
            {"text": "The customer service is adequate and standard.", "aspect": "customer service", "sentiment": "Neutral"},
        ]
        
        # Add more single-aspect examples for better coverage
        single_aspect_examples = [
            # Positive single aspects
            {"text": "The teaching style is outstanding and exceptional.", "aspect": "teaching style", "sentiment": "Positive"},
            {"text": "The grading system is fair and transparent.", "aspect": "grading", "sentiment": "Positive"},
            {"text": "The course material is comprehensive and well-organized.", "aspect": "course material", "sentiment": "Positive"},
            {"text": "The professor is excellent and inspiring.", "aspect": "professor", "sentiment": "Positive"},
            {"text": "The earnings growth is remarkable and impressive.", "aspect": "earnings", "sentiment": "Positive"},
            {"text": "The market performance is strong and stable.", "aspect": "market performance", "sentiment": "Positive"},
            {"text": "The user interface is intuitive and elegant.", "aspect": "user interface", "sentiment": "Positive"},
            {"text": "The software performance is fast and efficient.", "aspect": "performance", "sentiment": "Positive"},
            {"text": "The treatment is successful and effective.", "aspect": "treatment", "sentiment": "Positive"},
            {"text": "The medication is beneficial and helpful.", "aspect": "medication", "sentiment": "Positive"},
            {"text": "The product quality is superior and excellent.", "aspect": "product quality", "sentiment": "Positive"},
            {"text": "The customer service is outstanding and responsive.", "aspect": "customer service", "sentiment": "Positive"},
            
            # Negative single aspects
            {"text": "The teaching style is poor and ineffective.", "aspect": "teaching style", "sentiment": "Negative"},
            {"text": "The grading system is unfair and confusing.", "aspect": "grading", "sentiment": "Negative"},
            {"text": "The course material is outdated and irrelevant.", "aspect": "course material", "sentiment": "Negative"},
            {"text": "The professor is unhelpful and unresponsive.", "aspect": "professor", "sentiment": "Negative"},
            {"text": "The earnings are declining and disappointing.", "aspect": "earnings", "sentiment": "Negative"},
            {"text": "The market performance is weak and unstable.", "aspect": "market performance", "sentiment": "Negative"},
            {"text": "The user interface is confusing and difficult.", "aspect": "user interface", "sentiment": "Negative"},
            {"text": "The software performance is slow and buggy.", "aspect": "performance", "sentiment": "Negative"},
            {"text": "The treatment is ineffective and unsuccessful.", "aspect": "treatment", "sentiment": "Negative"},
            {"text": "The medication is harmful and dangerous.", "aspect": "medication", "sentiment": "Negative"},
            {"text": "The product quality is poor and defective.", "aspect": "product quality", "sentiment": "Negative"},
            {"text": "The customer service is terrible and unhelpful.", "aspect": "customer service", "sentiment": "Negative"},
        ]
        
        # Combine all synthetic examples
        synthetic_examples.extend(conflicting_examples)
        synthetic_examples.extend(neutral_examples)
        synthetic_examples.extend(single_aspect_examples)
        
        # Convert to DataFrame
        synthetic_df = pd.DataFrame(synthetic_examples)
        synthetic_df['label'] = synthetic_df['sentiment'].map({"Positive": 2, "Neutral": 1, "Negative": 0})
        
        # Combine with original data
        df_enhanced = pd.concat([df, synthetic_df], ignore_index=True)
        
        print(f"Enhanced dataset created. Total samples: {len(df_enhanced)}")
        print(f"Enhanced sentiment distribution:")
        print(df_enhanced['sentiment'].value_counts())
        
        return df_enhanced

    def preprocess_data(self, df, tokenizer):
        """Advanced preprocessing with better tokenization"""
        print("Preprocessing data with advanced tokenization...")
        
        # Stratified split to maintain class balance
        train_df, eval_df = train_test_split(
            df, 
            test_size=0.15,  # Smaller test set for more training data
            random_state=42, 
            stratify=df['label']
        )

        # Convert to Hugging Face Dataset
        train_dataset = Dataset.from_pandas(train_df)
        eval_dataset = Dataset.from_pandas(eval_df)

        def tokenize_function(examples):
            """Advanced tokenization with better formatting that emphasizes the aspect"""
            combined_texts = []
            for text, aspect in zip(examples['text'], examples['aspect']):
                # Clean and normalize the text
                text = str(text).strip()
                aspect = str(aspect).strip()
                # Use format that emphasizes the aspect - put aspect first to give it more attention
                # This helps the model focus on the specific aspect when there are conflicting aspects
                combined_text = f"Aspect: {aspect} | Text: {text}"
                combined_texts.append(combined_text)
            
            return tokenizer(
                combined_texts, 
                truncation=True, 
                padding='max_length', 
                max_length=256,  # Increased length for better context
                return_tensors=None
            )

        # Tokenize datasets
        tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
        tokenized_eval_dataset = eval_dataset.map(tokenize_function, batched=True)

        # Set format for PyTorch
        tokenized_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        tokenized_eval_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
        
        print(f"Data preprocessed. Train: {len(tokenized_train_dataset)}, Eval: {len(tokenized_eval_dataset)}")
        return tokenized_train_dataset, tokenized_eval_dataset

    def compute_metrics(self, eval_pred):
        """Advanced metrics computation"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
        
        # Track best accuracy
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            print(f"New best accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    def train_model(self):
        """Main training function optimized for high accuracy"""
        print("Starting High-Accuracy Training Pipeline")
        print("=" * 60)
        
        # Use a more powerful model
        MODEL_NAME = 'bert-base-uncased'
        tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
        
        # Load and preprocess data
        df = self.load_and_combine_data()
        df_enhanced = self.create_high_quality_synthetic_dataset(df)
        train_dataset, eval_dataset = self.preprocess_data(df_enhanced, tokenizer)

        # Load pre-trained model
        model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

        # Advanced training arguments optimized for high accuracy
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=20,  # More epochs for better learning
            per_device_train_batch_size=8,  # Smaller batch size for better gradients
            per_device_eval_batch_size=16,
            warmup_steps=500,  # More warmup steps
            weight_decay=0.01,
            learning_rate=1e-5,  # Lower learning rate for stability
            logging_dir='./logs',
            logging_steps=25,
            eval_strategy="steps",
            eval_steps=100,  # More frequent evaluation
            save_strategy="steps",
            save_steps=100,
            load_best_model_at_end=True,
            save_total_limit=3,
            seed=42,
            fp16=True,  # Mixed precision for efficiency
            gradient_accumulation_steps=4,  # Accumulate gradients
            dataloader_num_workers=4,
            remove_unused_columns=False,
            report_to=None,  # Disable wandb for simplicity
            metric_for_best_model="accuracy",
            greater_is_better=True,
        )

        # Create trainer with early stopping
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )

        print("\nStarting model training...")
        print("Target: 95%+ accuracy")
        print("-" * 40)
        
        # Train the model
        trainer.train()
        
        print("\nTraining completed!")
        
        # Final evaluation
        print("\nFinal Evaluation:")
        eval_results = trainer.evaluate()
        print(f"Final Accuracy: {eval_results['eval_accuracy']:.4f} ({eval_results['eval_accuracy']*100:.2f}%)")
        print(f"Final F1-Score: {eval_results['eval_f1']:.4f}")
        
        # Save the best model
        trainer.save_model('./results/best_model')
        tokenizer.save_pretrained('./results/best_model')
        
        # Save training history
        training_info = {
            'final_accuracy': eval_results['eval_accuracy'],
            'final_f1': eval_results['eval_f1'],
            'best_accuracy': self.best_accuracy,
            'training_date': datetime.now().isoformat(),
            'model_name': MODEL_NAME,
            'total_samples': len(df_enhanced),
            'train_samples': len(train_dataset),
            'eval_samples': len(eval_dataset)
        }
        
        os.makedirs('./results', exist_ok=True)
        with open('./results/training_info.json', 'w') as f:
            json.dump(training_info, f, indent=2)
        
        print(f"\nModel saved to ./results/best_model")
        print(f"Training info saved to ./results/training_info.json")
        
        if eval_results['eval_accuracy'] >= 0.95:
            print("SUCCESS: Target accuracy of 95%+ achieved!")
        else:
            print(f"Accuracy: {eval_results['eval_accuracy']*100:.2f}% (Target: 95%+)")
            print("Consider running additional training epochs or adjusting hyperparameters")
        
        return trainer, eval_results

def main():
    """Main function to run high-accuracy training"""
    trainer_instance = HighAccuracyTrainer()
    trainer, results = trainer_instance.train_model()
    
    return trainer, results

if __name__ == "__main__":
    main()
