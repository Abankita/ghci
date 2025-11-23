"""
Simple SHAP explanation demo for transaction categorization
Provides basic interpretability without requiring SHAP library
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd


def create_simple_explanation_demo():
    """
    Demo showing how to interpret transaction categorization predictions
    using coefficient analysis (similar to SHAP but simpler)
    """
    
    print("\n🔍 **AI Explanation Demo** (Simple Feature Importance)")
    print("=" * 60)
    
    # Sample data for explanation
    demo_data = [
        ("STARBUCKS COFFEE SHOP SEATTLE WA", "Dining"),
        ("WALMART SUPERCENTER NEW YORK NY", "Shopping"), 
        ("UBER TECHNOLOGIES SAN FRANCISCO CA", "Transportation"),
        ("NETFLIX STREAMING SERVICE", "Entertainment"),
        ("CVS PHARMACY HEALTH CENTER", "Healthcare")
    ]
    
    # Create simple pipeline for explanation
    vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
    classifier = LogisticRegression(random_state=42)
    
    # Prepare data
    texts = [item[0] for item in demo_data]
    labels = [item[1] for item in demo_data]
    
    # Fit vectorizer and get feature names
    X = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    
    # Fit classifier
    classifier.fit(X, labels)
    
    print("🎯 **Model Interpretation Results:**")
    print()
    
    # Show top features for each category
    for i, category in enumerate(classifier.classes_):
        print(f"📊 **{category} Category** - Top Predictive Features:")
        
        # Get coefficients for this category
        if len(classifier.classes_) > 2:
            coeffs = classifier.coef_[i]
        else:
            coeffs = classifier.coef_[0] if i == 1 else -classifier.coef_[0]
        
        # Get top positive coefficients
        top_indices = np.argsort(coeffs)[-5:][::-1]
        
        for rank, idx in enumerate(top_indices, 1):
            if coeffs[idx] > 0.01:  # Only show significant features
                feature_name = feature_names[idx]
                importance = coeffs[idx]
                print(f"   {rank}. '{feature_name}' → +{importance:.3f} (strongly indicates {category})")
        
        print()
    
    # Demo prediction explanation
    print("🔍 **Live Prediction Explanations:**")
    print()
    
    test_transactions = [
        "STARBUCKS COFFEE DOWNTOWN",
        "AMAZON PURCHASE ONLINE", 
        "SHELL GAS STATION FUEL"
    ]
    
    for transaction in test_transactions:
        print(f"📝 Analyzing: '{transaction}'")
        
        # Transform input
        X_test = vectorizer.transform([transaction])
        
        # Get prediction and probabilities
        prediction = classifier.predict([transaction])[0]
        probabilities = classifier.predict_proba([transaction])[0]
        confidence = max(probabilities)
        
        print(f"   🎯 Prediction: {prediction} (confidence: {confidence:.1%})")
        
        # Show feature contributions
        if len(classifier.classes_) > 2:
            # Multi-class: use the predicted class coefficients
            pred_class_idx = list(classifier.classes_).index(prediction)
            coeffs = classifier.coef_[pred_class_idx]
        else:
            # Binary: use appropriate coefficients
            coeffs = classifier.coef_[0]
        
        # Get feature values for this transaction
        feature_values = X_test.toarray()[0]
        
        # Calculate feature contributions
        contributions = coeffs * feature_values
        
        # Find top contributing features
        top_contrib_indices = np.argsort(np.abs(contributions))[-3:][::-1]
        
        print("   🔍 Key Contributing Factors:")
        for idx in top_contrib_indices:
            if abs(contributions[idx]) > 0.001:
                feature_name = feature_names[idx]
                contrib = contributions[idx]
                impact = "supports" if contrib > 0 else "opposes"
                print(f"      • '{feature_name}' {impact} {prediction} ({contrib:+.3f})")
        
        print()
    
    print("💡 **How This Works:**")
    print("   - Each word/phrase gets a 'weight' for each category")
    print("   - Positive weights = strong indicator for that category") 
    print("   - The model combines all weights to make final prediction")
    print("   - This is similar to SHAP explanations but simpler!")
    print()
    

if __name__ == "__main__":
    create_simple_explanation_demo()