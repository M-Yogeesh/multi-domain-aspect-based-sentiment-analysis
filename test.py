#!/usr/bin/env python3
"""
Test script for Multi-Domain Aspect-Based Sentiment Analysis
This script provides comprehensive testing of the trained model.
"""

import sys
import os
sys.path.append('tests')

from comprehensive_test import run_comprehensive_tests

if __name__ == "__main__":
    print("Testing Multi-Domain Aspect-Based Sentiment Analysis Model")
    print("=" * 70)
    
    try:
        run_comprehensive_tests()
    except Exception as e:
        print(f"Testing failed: {e}")
        sys.exit(1)
