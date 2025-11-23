# AI Transaction Categorizer - Simplified

A lightweight, practical transaction categorization system for fintech applications.

## 🎯 Quick F1 Score Check

**Most Important: Check your model's F1 score easily:**

```bash
python check_f1.py --create-sample
```

This will:
- ✅ Create sample transaction data (1000 samples)
- ✅ Train a simple but effective model
- ✅ Show **Macro F1 Score** (target: >0.90)
- ✅ Display per-category performance
- ✅ Generate detailed classification report

## 📊 Expected Output

```
🎯 **F1 SCORE RESULTS**
==============================
📊 **Macro F1 Score**: 1.0000
📊 Micro F1 Score: 1.0000
📊 Weighted F1 Score: 1.0000
✅ **TARGET ACHIEVED!** Macro F1: 1.0000 >= 0.9000
```

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install scikit-learn pandas numpy
   ```

2. **Check F1 performance:**
   ```bash
   python check_f1.py --create-sample
   ```

3. **Use your own data:**
   ```bash
   python check_f1.py --data your_data.csv
   ```

## 📁 Data Format

Your CSV file needs these columns:
- `text`: Transaction description (e.g., "STARBUCKS STORE #12345")
- `category`: Category label (e.g., "Dining", "Shopping")

Example:
```csv
text,category
STARBUCKS STORE #12345 SEATTLE WA,Dining
WALMART SUPERCENTER NEW YORK NY,Shopping
UBER TECHNOLOGIES SAN FRANCISCO CA,Transportation
```

## 🏷️ Built-in Categories

- **Dining** - Restaurants, coffee shops, food delivery
- **Shopping** - Retail stores, online shopping, general purchases  
- **Transportation** - Gas, rideshare, public transit, airlines
- **Entertainment** - Movies, streaming, games, fitness
- **Healthcare** - Pharmacies, medical visits, health services

## 🔧 Advanced Usage

### Custom Test Split
```bash
python check_f1.py --data your_data.csv --test-size 0.3
```

### Performance Tips
- **Minimum 100 samples** per category for reliable results
- **Balanced dataset** gives better Macro F1 scores
- **Clean transaction text** improves accuracy

## 📈 Understanding F1 Scores

- **Macro F1**: Average F1 across all categories (treats all categories equally)
- **Micro F1**: Overall accuracy across all samples  
- **Weighted F1**: F1 weighted by category frequency

**Target: Macro F1 > 0.90** (90%+ accuracy per category)

## 🎛️ Optional: API Service

If you want a web API (requires additional setup):

1. **Install API dependencies:**
   ```bash
   pip install fastapi uvicorn streamlit
   ```

2. **Start API server:**
   ```bash
   python -m src.api.main
   ```

3. **Launch dashboard:**
   ```bash
   streamlit run src/dashboard/app.py
   ```

## 💡 Why This Approach Works

- **TF-IDF + Logistic Regression**: Simple, fast, and effective for text classification
- **No complex dependencies**: Works without PyTorch/Transformers
- **Immediate results**: Get F1 scores in seconds
- **Production ready**: Easy to deploy and maintain

## 🔍 Troubleshooting

**Low F1 scores?**
- Check data quality (clean transaction text)
- Ensure balanced categories
- Add more training samples
- Verify correct category labels

**Import errors?**
- Install required packages: `pip install scikit-learn pandas numpy`
- Use Python 3.8+ 

This simplified approach gives you the core functionality for transaction categorization with excellent F1 performance, without the complexity of deep learning frameworks.