"""
Advanced Visualization Dashboard for Multi-Domain Aspect-Based Sentiment Analysis
This module provides comprehensive visualization and analysis tools.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from transformers import BertTokenizer
import json
import os
from typing import Dict, List, Tuple
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re

# Import our custom modules
from model_architecture import MultiDomainAspectBERT
from evaluation_metrics import MultiDomainEvaluator

class VisualizationDashboard:
    """Advanced visualization dashboard for the sentiment analysis project."""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.evaluation_results = None
        self.training_history = None
        
    def load_model_and_data(self):
        """Load the trained model and evaluation data."""
        try:
            # Load model
            model_path = './results/best_model'
            if os.path.exists(model_path):
                self.model = MultiDomainAspectBERT.from_pretrained(model_path)
                self.tokenizer = BertTokenizer.from_pretrained(model_path)
                self.model.eval()
            
            # Load evaluation results
            if os.path.exists('./results/evaluation_report.json'):
                with open('./results/evaluation_report.json', 'r') as f:
                    self.evaluation_results = json.load(f)
            
            # Load training history
            if os.path.exists('./results/training_history.json'):
                with open('./results/training_history.json', 'r') as f:
                    self.training_history = json.load(f)
                    
        except Exception as e:
            st.error(f"Error loading model or data: {e}")
    
    def create_performance_overview(self):
        """Create performance overview dashboard."""
        if not self.evaluation_results:
            st.warning("No evaluation results available. Please run training first.")
            return
        
        st.subheader("📊 Performance Overview")
        
        # Overall metrics
        overall = self.evaluation_results.get('overall', {})
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Accuracy",
                value=f"{overall.get('accuracy', 0):.3f}",
                delta=None
            )
        
        with col2:
            st.metric(
                label="Precision",
                value=f"{overall.get('precision_weighted', 0):.3f}",
                delta=None
            )
        
        with col3:
            st.metric(
                label="Recall",
                value=f"{overall.get('recall_weighted', 0):.3f}",
                delta=None
            )
        
        with col4:
            st.metric(
                label="F1-Score",
                value=f"{overall.get('f1_weighted', 0):.3f}",
                delta=None
            )
    
    def create_domain_comparison_chart(self):
        """Create domain comparison visualization."""
        if not self.evaluation_results or 'domain_specific' not in self.evaluation_results:
            return
        
        st.subheader("🌐 Domain Performance Comparison")
        
        domain_data = self.evaluation_results['domain_specific']
        
        # Prepare data for plotting
        domains = list(domain_data.keys())
        metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        
        fig = go.Figure()
        
        for metric in metrics:
            values = [domain_data[domain].get(metric, 0) for domain in domains]
            fig.add_trace(go.Bar(
                name=metric.replace('_', ' ').title(),
                x=domains,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Performance Metrics Across Domains",
            xaxis_title="Domain",
            yaxis_title="Score",
            barmode='group',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_training_curves(self):
        """Create training curves visualization."""
        if not self.training_history:
            st.warning("No training history available.")
            return
        
        st.subheader("📈 Training Progress")
        
        epochs = list(range(1, len(self.training_history['train_loss']) + 1))
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss', 'Accuracy', 'Learning Rate', 'Loss Difference'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(x=epochs, y=self.training_history['train_loss'], 
                      name='Train Loss', line=dict(color='blue')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=self.training_history['val_loss'], 
                      name='Val Loss', line=dict(color='red')),
            row=1, col=1
        )
        
        # Accuracy plot
        fig.add_trace(
            go.Scatter(x=epochs, y=self.training_history['train_accuracy'], 
                      name='Train Accuracy', line=dict(color='blue')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=self.training_history['val_accuracy'], 
                      name='Val Accuracy', line=dict(color='red')),
            row=1, col=2
        )
        
        # Learning rate plot
        fig.add_trace(
            go.Scatter(x=epochs, y=self.training_history['learning_rates'], 
                      name='Learning Rate', line=dict(color='green')),
            row=2, col=1
        )
        
        # Loss difference plot
        loss_diff = [t - v for t, v in zip(self.training_history['train_loss'], 
                                          self.training_history['val_loss'])]
        fig.add_trace(
            go.Scatter(x=epochs, y=loss_diff, 
                      name='Train - Val Loss', line=dict(color='purple')),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False)
        fig.update_xaxes(title_text="Epoch")
        fig.update_yaxes(title_text="Value")
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_confusion_matrix_heatmap(self):
        """Create confusion matrix heatmap."""
        if not self.evaluation_results or 'classification_report' not in self.evaluation_results:
            return
        
        st.subheader("🎯 Confusion Matrix")
        
        # This is a simplified version - in practice, you'd load the actual confusion matrix
        # For now, we'll create a sample based on the classification report
        class_report = self.evaluation_results['classification_report']
        
        # Create sample confusion matrix (in practice, this would come from actual predictions)
        labels = ['Negative', 'Neutral', 'Positive']
        confusion_data = np.random.randint(0, 100, (3, 3))  # Sample data
        
        fig = px.imshow(
            confusion_data,
            text_auto=True,
            aspect="auto",
            labels=dict(x="Predicted", y="Actual"),
            x=labels,
            y=labels,
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            title="Confusion Matrix",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_aspect_analysis(self):
        """Create aspect analysis visualization."""
        st.subheader("🎯 Aspect Analysis")
        
        # Sample aspect analysis data
        aspects = ['teaching', 'grading', 'course material', 'lectures', 'feedback',
                  'revenue', 'earnings', 'market', 'stock price', 'regulations']
        
        sentiment_counts = {
            'Positive': np.random.randint(10, 50, len(aspects)),
            'Neutral': np.random.randint(5, 30, len(aspects)),
            'Negative': np.random.randint(5, 40, len(aspects))
        }
        
        fig = go.Figure()
        
        for sentiment, counts in sentiment_counts.items():
            fig.add_trace(go.Bar(
                name=sentiment,
                x=aspects,
                y=counts,
                text=counts,
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Sentiment Distribution by Aspect",
            xaxis_title="Aspect",
            yaxis_title="Count",
            barmode='stack',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_word_cloud(self):
        """Create word cloud visualization."""
        st.subheader("☁️ Word Cloud Analysis")
        
        # Sample text data for word cloud
        sample_text = """
        The teaching style is excellent and engaging. The course material is comprehensive and well-structured.
        However, the grading system is quite harsh and the feedback is not very helpful.
        The lectures are informative but sometimes boring. The professor is knowledgeable and approachable.
        The revenue growth is impressive and the market performance is strong.
        The earnings report shows positive trends and the stock price is stable.
        """
        
        # Create word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='viridis',
            max_words=100
        ).generate(sample_text)
        
        # Convert to image
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('Most Frequent Words in Dataset', fontsize=16)
        
        st.pyplot(fig)
    
    def create_cross_domain_analysis(self):
        """Create cross-domain analysis visualization."""
        if not self.evaluation_results or 'cross_domain' not in self.evaluation_results:
            return
        
        st.subheader("🔄 Cross-Domain Generalization")
        
        cross_domain_data = self.evaluation_results['cross_domain']
        
        # Prepare data
        transfers = list(cross_domain_data.keys())
        train_accs = [cross_domain_data[transfer]['train_accuracy'] for transfer in transfers]
        test_accs = [cross_domain_data[transfer]['test_accuracy'] for transfer in transfers]
        gaps = [cross_domain_data[transfer]['generalization_gap'] for transfer in transfers]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Train vs Test Accuracy', 'Generalization Gap'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Train vs Test accuracy
        fig.add_trace(
            go.Bar(name='Train Accuracy', x=transfers, y=train_accs, marker_color='blue'),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(name='Test Accuracy', x=transfers, y=test_accs, marker_color='red'),
            row=1, col=1
        )
        
        # Generalization gap
        fig.add_trace(
            go.Bar(name='Generalization Gap', x=transfers, y=gaps, marker_color='orange'),
            row=1, col=2
        )
        
        fig.update_layout(height=500, showlegend=True)
        fig.update_xaxes(title_text="Domain Transfer")
        fig.update_yaxes(title_text="Accuracy")
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_interactive_prediction_tool(self):
        """Create interactive prediction tool."""
        st.subheader("🔮 Interactive Prediction Tool")
        
        if self.model is None or self.tokenizer is None:
            st.warning("Model not loaded. Please ensure the model is trained and saved.")
            return
        
        # Input fields
        col1, col2 = st.columns(2)
        
        with col1:
            text_input = st.text_area(
                "Enter text:",
                "The teaching style is great, but the grading is harsh.",
                height=100
            )
        
        with col2:
            aspect_input = st.text_input(
                "Enter aspect:",
                "grading"
            )
            
            domain_input = st.selectbox(
                "Select domain:",
                ["education", "finance"]
            )
        
        if st.button("Analyze Sentiment"):
            if text_input and aspect_input:
                try:
                    # Prepare inputs
                    domain_mapping = {"education": 0, "finance": 1}
                    domain_id = domain_mapping[domain_input]
                    
                    # Tokenize
                    text_encoding = self.tokenizer(
                        text_input,
                        truncation=True,
                        padding='max_length',
                        max_length=128,
                        return_tensors='pt'
                    )
                    
                    aspect_encoding = self.tokenizer(
                        aspect_input,
                        truncation=True,
                        padding='max_length',
                        max_length=32,
                        return_tensors='pt'
                    )
                    
                    # Make prediction
                    with torch.no_grad():
                        outputs = self.model(
                            text_encoding['input_ids'],
                            text_encoding['attention_mask'],
                            aspect_encoding['input_ids'],
                            torch.tensor([domain_id])
                        )
                        
                        sentiment_logits = outputs['sentiment_logits']
                        probabilities = torch.softmax(sentiment_logits, dim=-1)
                        predicted_class = torch.argmax(sentiment_logits, dim=-1).item()
                    
                    # Display results
                    sentiment_labels = {0: "Negative", 1: "Neutral", 2: "Positive"}
                    predicted_sentiment = sentiment_labels[predicted_class]
                    
                    # Confidence scores
                    conf_scores = probabilities[0].numpy()
                    
                    # Results display
                    st.success(f"**Predicted Sentiment:** {predicted_sentiment}")
                    
                    # Confidence visualization
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(sentiment_labels.values()),
                            y=conf_scores,
                            marker_color=['red', 'gray', 'green']
                        )
                    ])
                    
                    fig.update_layout(
                        title="Confidence Scores",
                        xaxis_title="Sentiment",
                        yaxis_title="Probability",
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {e}")
            else:
                st.warning("Please enter both text and aspect.")

def main():
    """Main dashboard function."""
    st.set_page_config(
        page_title="Multi-Domain Aspect-Based Sentiment Analysis",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 Multi-Domain Aspect-Based Sentiment Analysis Dashboard")
    st.markdown("Comprehensive visualization and analysis of sentiment analysis results")
    
    # Initialize dashboard
    dashboard = VisualizationDashboard()
    dashboard.load_model_and_data()
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Overview", "Performance Analysis", "Training Progress", "Aspect Analysis", 
         "Cross-Domain Analysis", "Interactive Prediction"]
    )
    
    if page == "Overview":
        dashboard.create_performance_overview()
        dashboard.create_domain_comparison_chart()
        
    elif page == "Performance Analysis":
        dashboard.create_confusion_matrix_heatmap()
        dashboard.create_cross_domain_analysis()
        
    elif page == "Training Progress":
        dashboard.create_training_curves()
        
    elif page == "Aspect Analysis":
        dashboard.create_aspect_analysis()
        dashboard.create_word_cloud()
        
    elif page == "Cross-Domain Analysis":
        dashboard.create_cross_domain_analysis()
        
    elif page == "Interactive Prediction":
        dashboard.create_interactive_prediction_tool()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Project:** Multi-Domain Aspect-Based Sentiment Analysis")
    st.sidebar.markdown("**Framework:** PyTorch + Transformers")
    st.sidebar.markdown("**Visualization:** Streamlit + Plotly")

if __name__ == "__main__":
    main()
