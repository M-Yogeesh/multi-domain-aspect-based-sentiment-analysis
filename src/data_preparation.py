"""
Data Preparation Module for Multi-Domain Aspect-Based Sentiment Analysis
This module handles data loading, preprocessing, and augmentation for multiple domains.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

class DataPreprocessor:
    """Handles data preprocessing for multi-domain aspect-based sentiment analysis."""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text data."""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_aspects(self, text: str, aspect: str) -> Dict[str, str]:
        """Extract aspect-related information from text."""
        # Simple aspect extraction - can be enhanced with NER
        aspect_words = aspect.lower().split()
        text_words = text.lower().split()
        
        # Find aspect position in text
        aspect_position = -1
        for i, word in enumerate(text_words):
            if any(aw in word for aw in aspect_words):
                aspect_position = i
                break
        
        return {
            'aspect_position': aspect_position,
            'aspect_length': len(aspect_words),
            'text_length': len(text_words)
        }
    
    def augment_data(self, df: pd.DataFrame, augmentation_factor: int = 2) -> pd.DataFrame:
        """Data augmentation using synonym replacement and paraphrasing."""
        augmented_data = []
        
        for _, row in df.iterrows():
            # Original data
            augmented_data.append(row.to_dict())
            
            # Simple augmentation: word shuffling for neutral sentiment
            if row['sentiment'] == 'Neutral' and augmentation_factor > 1:
                words = row['text'].split()
                if len(words) > 3:
                    # Shuffle words while keeping first and last
                    middle_words = words[1:-1]
                    np.random.shuffle(middle_words)
                    augmented_text = ' '.join([words[0]] + middle_words + [words[-1]])
                    augmented_row = row.copy()
                    augmented_row['text'] = augmented_text
                    augmented_data.append(augmented_row)
        
        return pd.DataFrame(augmented_data)

class MultiDomainDataLoader:
    """Loads and combines data from multiple domains."""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.domain_mapping = {
            'education': ['teaching', 'course', 'professor', 'student', 'grade', 'lecture'],
            'finance': ['stock', 'market', 'revenue', 'earnings', 'investment', 'trading'],
            'technology': ['software', 'hardware', 'performance', 'feature', 'interface'],
            'healthcare': ['treatment', 'patient', 'medical', 'health', 'doctor'],
            'retail': ['product', 'service', 'price', 'quality', 'delivery']
        }
    
    def load_domain_data(self, file_path: str, domain: str) -> pd.DataFrame:
        """Load data from a specific domain file."""
        try:
            df = pd.read_csv(file_path)
            df['domain'] = domain
            df['text'] = df['text'].apply(self.preprocessor.clean_text)
            df['aspect'] = df['aspect'].apply(self.preprocessor.clean_text)
            return df
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return pd.DataFrame()
    
    def combine_domains(self, domain_files: Dict[str, str]) -> pd.DataFrame:
        """Combine data from multiple domains."""
        combined_df = pd.DataFrame()
        
        for domain, file_path in domain_files.items():
            domain_df = self.load_domain_data(file_path, domain)
            if not domain_df.empty:
                combined_df = pd.concat([combined_df, domain_df], ignore_index=True)
        
        return combined_df
    
    def balance_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Balance the dataset across domains and sentiments."""
        # Calculate class weights
        sentiment_counts = df['sentiment'].value_counts()
        max_count = sentiment_counts.max()
        
        balanced_data = []
        for sentiment in df['sentiment'].unique():
            sentiment_data = df[df['sentiment'] == sentiment]
            if len(sentiment_data) < max_count:
                # Oversample minority class
                oversampled = sentiment_data.sample(
                    n=max_count, 
                    replace=True, 
                    random_state=42
                )
                balanced_data.append(oversampled)
            else:
                balanced_data.append(sentiment_data)
        
        return pd.concat(balanced_data, ignore_index=True)
    
    def create_train_test_split(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create stratified train-test split maintaining domain distribution."""
        # Ensure we have examples from each domain in both train and test
        train_data = []
        test_data = []
        
        for domain in df['domain'].unique():
            domain_df = df[df['domain'] == domain]
            if len(domain_df) > 1:
                train_domain, test_domain = train_test_split(
                    domain_df, 
                    test_size=test_size, 
                    random_state=42,
                    stratify=domain_df['sentiment']
                )
                train_data.append(train_domain)
                test_data.append(test_domain)
            else:
                # If only one example, put it in training
                train_data.append(domain_df)
        
        train_df = pd.concat(train_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True)
        
        return train_df, test_df

def main():
    """Example usage of the data preparation module."""
    # Initialize data loader
    loader = MultiDomainDataLoader()
    
    # Define domain files
    domain_files = {
        'education': 'data/education.csv',
        'finance': 'data/finance.csv'
    }
    
    # Load and combine data
    print("Loading multi-domain data...")
    combined_df = loader.combine_domains(domain_files)
    print(f"Loaded {len(combined_df)} samples from {combined_df['domain'].nunique()} domains")
    
    # Balance dataset
    print("Balancing dataset...")
    balanced_df = loader.balance_dataset(combined_df)
    print(f"Balanced dataset: {len(balanced_df)} samples")
    
    # Create train-test split
    print("Creating train-test split...")
    train_df, test_df = loader.create_train_test_split(balanced_df)
    print(f"Train: {len(train_df)} samples, Test: {len(test_df)} samples")
    
    # Save processed data
    train_df.to_csv('data/train_processed.csv', index=False)
    test_df.to_csv('data/test_processed.csv', index=False)
    print("Processed data saved to data/ directory")
    
    # Display statistics
    print("\nDataset Statistics:")
    print("=" * 50)
    print("Domain Distribution:")
    print(combined_df['domain'].value_counts())
    print("\nSentiment Distribution:")
    print(combined_df['sentiment'].value_counts())
    print("\nDomain-Sentiment Cross-tabulation:")
    print(pd.crosstab(combined_df['domain'], combined_df['sentiment']))

if __name__ == "__main__":
    main()
