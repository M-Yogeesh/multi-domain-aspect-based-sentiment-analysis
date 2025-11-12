#!/usr/bin/env python3
"""
Main training script for Multi-Domain Aspect-Based Sentiment Analysis
Uses optimized training with GPU support.
"""

from train_optimized import main

if __name__ == "__main__":
    try:
        trainer, results = main()
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("Model saved to: ./results/best_model")
        print("You can now run the dashboard with: streamlit run app.py")
        print("You can test the model with: python3 test.py")
        print("=" * 60)
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
