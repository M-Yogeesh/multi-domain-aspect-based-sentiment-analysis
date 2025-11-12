# Multi-Domain Aspect-Based Sentiment Analysis

A comprehensive implementation of aspect-based sentiment analysis across multiple domains using advanced transformer architectures.

## 🎯 Project Overview

This project implements a sophisticated multi-domain aspect-based sentiment analysis system that can analyze sentiment for specific aspects within text across different domains (Education, Finance, Technology, Healthcare, Retail).

## 📁 Project Structure

```
nlp/
├── app.py                          # Main Streamlit dashboard
├── train.py                        # Main training script (wrapper)
├── test.py                         # Main testing script (wrapper)
├── requirements.txt                # Dependencies
├── README.md                       # This file
├── data/                           # Data directory
│   ├── education.csv
│   ├── finance.csv
│   ├── technology.csv
│   ├── healthcare.csv
│   ├── retail.csv
│   └── combined_dataset.csv
├── src/                            # Source code modules
│   ├── model_architecture.py       # Advanced model implementations
│   ├── data_preparation.py         # Data loading and preprocessing
│   ├── evaluation_metrics.py       # Comprehensive evaluation
│   └── visualization_dashboard.py  # Advanced dashboard
├── scripts/                        # Training scripts
│   └── robust_train.py             # Robust training pipeline
├── tests/                          # Testing scripts
│   └── comprehensive_test.py       # Comprehensive model testing
└── results/                        # Training results (created after training)
    └── best_model/                 # Saved model
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

This will:
- Load data from all domains in the `data/` directory
- Create extensive synthetic examples for better aspect-specific learning
- Train the model for 15 epochs with robust settings
- Save the best model to `./results/best_model`

### 3. Test the Model

```bash
python test.py
```

This will run comprehensive tests to verify the model works correctly.

### 4. Run the Dashboard

```bash
streamlit run app.py
```

This will launch an interactive web dashboard where you can:
- Enter text and specify aspects to analyze
- See real-time sentiment predictions
- View confidence scores and probability distributions
- Test with example cases

## 📊 Usage Examples

### Basic Prediction

The dashboard provides quick test buttons for common scenarios:

- **Teaching Style**: "The teaching style is great, but the grading is harsh." → Aspect: "teaching style" → Expected: Positive
- **Grading**: Same text → Aspect: "grading" → Expected: Negative
- **Finance**: "The earnings report shows strong growth but market volatility is concerning." → Aspect: "earnings" → Expected: Positive
- **Technology**: "The user interface is intuitive but the performance is slow." → Aspect: "user interface" → Expected: Positive

### Interactive Mode

You can also enter your own text and aspects for analysis. The model will:
1. Analyze the sentiment for the specified aspect
2. Show confidence scores
3. Display probability distribution across all sentiment classes

## 🔧 Key Features

### Multi-Domain Support
- **Education**: Teaching style, grading, course material, lectures, feedback
- **Finance**: Earnings, revenue, market volatility, stock performance
- **Technology**: User interface, performance, features, software quality
- **Healthcare**: Treatment effectiveness, side effects, recovery time
- **Retail**: Product quality, customer service, pricing, delivery

### Advanced Architecture
- BERT-based transformer model
- Aspect-aware attention mechanisms
- Multi-domain adaptation
- Comprehensive synthetic data generation

### Robust Training
- 15 training epochs
- Extensive synthetic examples covering edge cases
- Stratified train-test splits
- Best model selection based on validation performance

## 📈 Model Performance

The model is designed to handle complex scenarios including:
- Conflicting aspects in the same sentence
- Multiple positive/negative aspects
- Neutral sentiment cases
- Cross-domain generalization
- Negation and comparative statements

## 🛠️ Development

### Adding New Domains

1. Add your domain CSV file to the `data/` directory
2. Update the domain loading in `scripts/robust_train.py`
3. Retrain the model with `python train.py`

### Customizing Training

Edit `scripts/robust_train.py` to modify:
- Training epochs
- Learning rates
- Batch sizes
- Synthetic data generation
- Model architecture parameters

## 📞 Support

For questions or issues:
1. Check the comprehensive test results with `python test.py`
2. Review the training logs in the console output
3. Ensure all dependencies are installed correctly

---

**Note**: This project requires a trained model to function. Always run `python train.py` before using the dashboard.