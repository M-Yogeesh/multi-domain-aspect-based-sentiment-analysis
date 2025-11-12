import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch

def load_and_combine_data():
    """
    Loads data from multiple domains and combines them.
    """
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
    
    print(f"Data loaded and combined successfully. Total samples: {len(df_combined)}")
    return df_combined

def create_extensive_synthetic_dataset(df):
    """
    Create an extensive synthetic dataset covering all edge cases.
    """
    synthetic_examples = [
        # Original problematic case and variations
        {"text": "The teaching style is great, but the grading is harsh.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching style is great, but the grading is harsh.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The teaching approach is excellent, but the grading criteria are too strict.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The teaching approach is excellent, but the grading criteria are too strict.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The professor's method is clear, but the homework is excessive.", "aspect": "teaching method", "sentiment": "Positive"},
        {"text": "The professor's method is clear, but the homework is excessive.", "aspect": "homework", "sentiment": "Negative"},
        
        # Conflicting aspects variations
        {"text": "The professor is excellent but the assignments are terrible.", "aspect": "professor", "sentiment": "Positive"},
        {"text": "The professor is excellent but the assignments are terrible.", "aspect": "assignments", "sentiment": "Negative"},
        {"text": "The instructor is knowledgeable but the course material is outdated.", "aspect": "professor", "sentiment": "Positive"},
        {"text": "The instructor is knowledgeable but the course material is outdated.", "aspect": "course material", "sentiment": "Negative"},
        
        # Multiple positive aspects
        {"text": "The course material is comprehensive and the feedback is helpful.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The course material is comprehensive and the feedback is helpful.", "aspect": "feedback", "sentiment": "Positive"},
        {"text": "The lectures are engaging and the professor is knowledgeable.", "aspect": "lectures", "sentiment": "Positive"},
        {"text": "The lectures are engaging and the professor is knowledgeable.", "aspect": "professor", "sentiment": "Positive"},
        
        # Multiple negative aspects
        {"text": "The lectures are boring and the grading is unfair.", "aspect": "lectures", "sentiment": "Negative"},
        {"text": "The lectures are boring and the grading is unfair.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The assignments are difficult and the feedback is unhelpful.", "aspect": "assignments", "sentiment": "Negative"},
        {"text": "The assignments are difficult and the feedback is unhelpful.", "aspect": "feedback", "sentiment": "Negative"},
        
        # Mixed with neutral
        {"text": "The teaching style is okay, but the course material is excellent.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The teaching style is okay, but the course material is excellent.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The professor is average, but the assignments are well-designed.", "aspect": "professor", "sentiment": "Neutral"},
        {"text": "The professor is average, but the assignments are well-designed.", "aspect": "assignments", "sentiment": "Positive"},
        
        # Negation cases
        {"text": "The teaching style is not good, but the grading is fair.", "aspect": "teaching style", "sentiment": "Negative"},
        {"text": "The teaching style is not good, but the grading is fair.", "aspect": "grading", "sentiment": "Positive"},
        {"text": "The course material is not helpful, but the professor is excellent.", "aspect": "course material", "sentiment": "Negative"},
        {"text": "The course material is not helpful, but the professor is excellent.", "aspect": "professor", "sentiment": "Positive"},
        
        # Complex sentences
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "While the teaching style is engaging, the grading system is confusing, and the assignments are challenging.", "aspect": "assignments", "sentiment": "Neutral"},
        
        # Finance domain
        {"text": "The earnings report shows strong growth but the market volatility is concerning.", "aspect": "earnings", "sentiment": "Positive"},
        {"text": "The earnings report shows strong growth but the market volatility is concerning.", "aspect": "market volatility", "sentiment": "Negative"},
        {"text": "The revenue is impressive and the profit margins are healthy.", "aspect": "revenue", "sentiment": "Positive"},
        {"text": "The revenue is impressive and the profit margins are healthy.", "aspect": "profit margins", "sentiment": "Positive"},
        
        # Technology domain
        {"text": "The user interface is intuitive but the performance is slow.", "aspect": "user interface", "sentiment": "Positive"},
        {"text": "The user interface is intuitive but the performance is slow.", "aspect": "performance", "sentiment": "Negative"},
        {"text": "The software is reliable and the features are comprehensive.", "aspect": "software", "sentiment": "Positive"},
        {"text": "The software is reliable and the features are comprehensive.", "aspect": "features", "sentiment": "Positive"},
        
        # Healthcare domain
        {"text": "The treatment is effective but the side effects are severe.", "aspect": "treatment", "sentiment": "Positive"},
        {"text": "The treatment is effective but the side effects are severe.", "aspect": "side effects", "sentiment": "Negative"},
        {"text": "The medication is helpful and the recovery time is short.", "aspect": "medication", "sentiment": "Positive"},
        {"text": "The medication is helpful and the recovery time is short.", "aspect": "recovery time", "sentiment": "Positive"},
        
        # Retail domain
        {"text": "The product quality is excellent but the customer service is poor.", "aspect": "product quality", "sentiment": "Positive"},
        {"text": "The product quality is excellent but the customer service is poor.", "aspect": "customer service", "sentiment": "Negative"},
        {"text": "The pricing is reasonable and the delivery is fast.", "aspect": "pricing", "sentiment": "Positive"},
        {"text": "The pricing is reasonable and the delivery is fast.", "aspect": "delivery", "sentiment": "Positive"},
        
        # Comparative cases
        {"text": "The course material is better than expected, but the professor is worse than previous ones.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The course material is better than expected, but the professor is worse than previous ones.", "aspect": "professor", "sentiment": "Negative"},
        
        # Ambiguous/neutral cases
        {"text": "The teaching style is different from what I expected.", "aspect": "teaching style", "sentiment": "Neutral"},
        {"text": "The grading system is reasonable.", "aspect": "grading", "sentiment": "Neutral"},
        {"text": "The course material is adequate.", "aspect": "course material", "sentiment": "Neutral"},
        {"text": "The feedback is okay.", "aspect": "feedback", "sentiment": "Neutral"},
        
        # Single aspect examples
        {"text": "The teaching style is excellent.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The grading is too harsh.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The course material is comprehensive.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The feedback is helpful.", "aspect": "feedback", "sentiment": "Positive"},
        {"text": "The assignments are challenging.", "aspect": "assignments", "sentiment": "Neutral"},
        {"text": "The lectures are boring.", "aspect": "lectures", "sentiment": "Negative"},
        
        # Very long sentences
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "course material", "sentiment": "Positive"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "grading", "sentiment": "Negative"},
        {"text": "The professor's teaching style is engaging and interactive, the course material is comprehensive and well-organized, but the grading system is confusing and the assignments are too numerous.", "aspect": "assignments", "sentiment": "Negative"},
        
        # Edge cases with synonyms and variations
        {"text": "The instructor's approach is clear but the homework is excessive.", "aspect": "teaching method", "sentiment": "Positive"},
        {"text": "The instructor's approach is clear but the homework is excessive.", "aspect": "homework", "sentiment": "Negative"},
        {"text": "The lecturer's style is engaging but the evaluation is harsh.", "aspect": "teaching style", "sentiment": "Positive"},
        {"text": "The lecturer's style is engaging but the evaluation is harsh.", "aspect": "grading", "sentiment": "Negative"},
        
        # More complex negation patterns
        {"text": "The teaching is not effective, but the materials are useful.", "aspect": "teaching", "sentiment": "Negative"},
        {"text": "The teaching is not effective, but the materials are useful.", "aspect": "materials", "sentiment": "Positive"},
        {"text": "The professor is not helpful, but the course content is good.", "aspect": "professor", "sentiment": "Negative"},
        {"text": "The professor is not helpful, but the course content is good.", "aspect": "course content", "sentiment": "Positive"},
    ]
    
    # Convert to DataFrame
    synthetic_df = pd.DataFrame(synthetic_examples)
    synthetic_df['label'] = synthetic_df['sentiment'].map({"Positive": 2, "Neutral": 1, "Negative": 0})
    
    # Combine with original data
    df_enhanced = pd.concat([df, synthetic_df], ignore_index=True)
    
    print(f"Enhanced dataset with extensive synthetic examples. Total samples: {len(df_enhanced)}")
    return df_enhanced

def preprocess_data(df, tokenizer):
    """
    Prepares the data for the Transformer model with improved tokenization.
    """
    # Split data with stratification
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

    # Convert to Hugging Face Dataset
    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)

    def tokenize_function(examples):
        # Create aspect-aware input with better formatting
        # Aspect first to emphasize it and help with conflicting aspects
        combined_texts = []
        for text, aspect in zip(examples['text'], examples['aspect']):
            # Clean and normalize the text
            text = str(text).strip()
            aspect = str(aspect).strip()
            # Use format that emphasizes the aspect - put aspect first
            combined_text = f"Aspect: {aspect} | Text: {text}"
            combined_texts.append(combined_text)
        
        return tokenizer(combined_texts, truncation=True, padding='max_length', max_length=128)

    # Tokenize datasets
    tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
    tokenized_eval_dataset = eval_dataset.map(tokenize_function, batched=True)

    # Set format for PyTorch
    tokenized_train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    tokenized_eval_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
    
    print("Data preprocessed and tokenized.")
    return tokenized_train_dataset, tokenized_eval_dataset

def compute_metrics(pred):
    """
    Computes evaluation metrics: Precision, Recall, F1-score, Accuracy.
    """
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    # Model and Tokenizer Selection
    MODEL_NAME = 'bert-base-uncased'
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    
    # Load and preprocess data
    df = load_and_combine_data()
    df_enhanced = create_extensive_synthetic_dataset(df)
    train_dataset, eval_dataset = preprocess_data(df_enhanced, tokenizer)

    # Load pre-trained model
    model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    # Training arguments with improved settings for robustness
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=15,  # More epochs for better learning
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=300,  # More warmup steps
        weight_decay=0.01,
        learning_rate=3e-6,  # Lower learning rate for stability
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=2,
        seed=42,
        fp16=True,
        gradient_accumulation_steps=2,
        dataloader_num_workers=4,  # Parallel data loading
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nStarting robust model fine-tuning...")
    trainer.train()
    print("\nModel training complete.")

    # Evaluate the final model
    print("\nEvaluating the fine-tuned model...")
    eval_results = trainer.evaluate()
    print("\nEvaluation Results:")
    print(eval_results)
    
    # Save the best model and tokenizer
    trainer.save_model('./results/best_model')
    tokenizer.save_pretrained('./results/best_model')
    print("\nBest model saved to ./results/best_model")

if __name__ == "__main__":
    main()
