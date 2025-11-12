import streamlit as st
import torch
from transformers import BertForSequenceClassification, BertTokenizer
import re

@st.cache_resource
def load_model_and_tokenizer():
    model_path = './results/best_model'
    try:
        model = BertForSequenceClassification.from_pretrained(model_path)
        tokenizer = BertTokenizer.from_pretrained(model_path)
        return model, tokenizer
    except OSError:
        return None, None

def clean_text(text):
    """Clean and normalize input text"""
    if not text:
        return ""
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text.strip())
    return text

def validate_inputs(text, aspect):
    """Validate user inputs"""
    errors = []
    if not text or len(text.strip()) < 3:
        errors.append("Text must be at least 3 characters long")
    if not aspect or len(aspect.strip()) < 2:
        errors.append("Aspect must be at least 2 characters long")
    if len(text) > 500:
        errors.append("Text is too long (max 500 characters)")
    if len(aspect) > 50:
        errors.append("Aspect is too long (max 50 characters)")
    return errors

model, tokenizer = load_model_and_tokenizer()

st.title("Multi-Domain Aspect-Based Sentiment Analysis")
st.markdown(
    "This dashboard provides **aspect-level sentiment analysis** across multiple domains. "
    "Enter any text and specify an aspect to analyze its sentiment."
)

# Sidebar with examples
with st.sidebar:
    st.header("Example Inputs")
    st.markdown("**Education:**")
    st.code("Text: The teaching style is great, but the grading is harsh.\nAspect: teaching style")
    
    st.markdown("**Finance:**")
    st.code("Text: The earnings report shows strong growth.\nAspect: earnings")
    
    st.markdown("**Technology:**")
    st.code("Text: The user interface is intuitive but performance is slow.\nAspect: user interface")
    
    st.markdown("**Healthcare:**")
    st.code("Text: The treatment is effective but side effects are severe.\nAspect: treatment")
    
    st.markdown("**Retail:**")
    st.code("Text: Product quality is excellent but customer service is poor.\nAspect: product quality")

if model is None or tokenizer is None:
    st.error("Model not found. Please run `python train.py` first to train and save the model.")
    st.stop()

label_map = {2: "Positive", 1: "Neutral", 0: "Negative"}

# Input section
col1, col2 = st.columns([2, 1])

with col1:
    text_input = st.text_area(
        "Enter your text:", 
        "The teaching style is great, but the grading is harsh.",
        height=100,
        help="Enter any sentence or paragraph you want to analyze"
    )

with col2:
    aspect_input = st.text_input(
        "Enter the aspect to analyze:", 
        "teaching style",
        help="Specify which aspect of the text you want to analyze"
    )

# Quick test buttons
st.markdown("**Quick Tests:**")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("Test Teaching Style"):
        st.session_state.text = "The teaching style is great, but the grading is harsh."
        st.session_state.aspect = "teaching style"

with col2:
    if st.button("Test Grading"):
        st.session_state.text = "The teaching style is great, but the grading is harsh."
        st.session_state.aspect = "grading"

with col3:
    if st.button("Test Finance"):
        st.session_state.text = "The earnings report shows strong growth but market volatility is concerning."
        st.session_state.aspect = "earnings"

with col4:
    if st.button("Test Technology"):
        st.session_state.text = "The user interface is intuitive but the performance is slow."
        st.session_state.aspect = "user interface"

# Update inputs if quick test was clicked
if hasattr(st.session_state, 'text'):
    text_input = st.session_state.text
    aspect_input = st.session_state.aspect
    del st.session_state.text
    del st.session_state.aspect

if st.button("Analyze Sentiment", type="primary"):
    # Clean inputs
    text_input = clean_text(text_input)
    aspect_input = clean_text(aspect_input)
    
    # Validate inputs
    errors = validate_inputs(text_input, aspect_input)
    
    if errors:
        for error in errors:
            st.error(f"{error}")
    else:
        try:
            # Tokenize inputs and make prediction using the same format as training
            # Aspect first to emphasize it and help with conflicting aspects
            combined_text = f"Aspect: {aspect_input} | Text: {text_input}"
            inputs = tokenizer(
                combined_text,
                return_tensors="pt",
                truncation=True,
                padding=True
            )
            
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
            
            prediction_idx = torch.argmax(logits, dim=-1).item()
            prediction_label = label_map.get(prediction_idx, "Unknown")
            confidence = probabilities[0][prediction_idx].item()
            
            # Display results
            st.subheader("Analysis Result")
            
            # Create columns for better layout
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Text:** '{text_input}'")
                st.write(f"**Aspect:** '{aspect_input}'")
            
            with col2:
                st.metric("Confidence", f"{confidence:.1%}")
            
            # Display prediction with appropriate styling
            if prediction_label == "Positive":
                st.success(f"**Predicted Sentiment:** {prediction_label}")
            elif prediction_label == "Negative":
                st.error(f"**Predicted Sentiment:** {prediction_label}")
            else:
                st.info(f"**Predicted Sentiment:** {prediction_label}")
            
            # Show probability distribution
            st.subheader("Probability Distribution")
            prob_data = {
                'Sentiment': ['Negative', 'Neutral', 'Positive'],
                'Probability': [
                    probabilities[0][0].item(),
                    probabilities[0][1].item(),
                    probabilities[0][2].item()
                ]
            }
            st.bar_chart(prob_data, x='Sentiment', y='Probability')
            
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            st.info("Please try again with different input.")

# Footer
st.markdown("---")
st.markdown("**Tips:**")
st.markdown("- Be specific with your aspect (e.g., 'teaching style' not just 'teaching')")
st.markdown("- The model works best with clear, well-structured sentences")
st.markdown("- Try different aspects of the same text to see how sentiment varies")