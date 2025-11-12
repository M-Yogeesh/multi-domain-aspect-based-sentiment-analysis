# How to Run the App

## Quick Start Commands

### Option 1: Simple Command
```bash
cd /home/yogi/nlp
source venv/bin/activate
streamlit run app.py
```

### Option 2: With Custom Port
```bash
cd /home/yogi/nlp
source venv/bin/activate
streamlit run app.py --server.port 8501
```

### Option 3: One-liner
```bash
cd /home/yogi/nlp && source venv/bin/activate && streamlit run app.py
```

## What Happens Next

1. The app will start and show output like:
   ```
   You can now view your Streamlit app in your browser.
   
   Local URL: http://localhost:8501
   Network URL: http://192.168.x.x:8501
   ```

2. **Open your browser** and go to:
   - **Local URL**: http://localhost:8501
   - Or click the link that appears in the terminal

3. The app will show:
   - Input fields for text and aspect
   - Quick test buttons
   - Sentiment prediction results
   - Confidence scores

## To Stop the App

Press `Ctrl + C` in the terminal where the app is running.

## Troubleshooting

If port 8501 is busy, use a different port:
```bash
streamlit run app.py --server.port 8502
```

## Test the Model First (Optional)

Before running the app, you can test the model:
```bash
python3 simple_test.py
```

Or run comprehensive tests:
```bash
python3 test.py
```

