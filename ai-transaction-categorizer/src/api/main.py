"""
FastAPI service for transaction categorization
Provides RESTful API endpoints for real-time categorization
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Union
import uvicorn
import logging
import asyncio
from pathlib import Path
import torch
import numpy as np
from datetime import datetime
import json

from ..models.categorizer import CategoryTrainer, TransactionCategorizer
from ..models.features import FeatureExtractor
from ..utils.explainer import SHAPExplainer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class TransactionRequest(BaseModel):
    """Single transaction categorization request"""
    transaction_text: str = Field(..., description="Transaction description text")
    amount: Optional[float] = Field(None, description="Transaction amount")
    timestamp: Optional[datetime] = Field(None, description="Transaction timestamp")
    return_explanation: bool = Field(False, description="Include SHAP explanation")

class BatchRequest(BaseModel):
    """Batch transaction categorization request"""
    transactions: List[TransactionRequest] = Field(..., description="List of transactions")
    batch_size: int = Field(32, description="Batch processing size")

class CategoryPrediction(BaseModel):
    """Category prediction response"""
    category: str = Field(..., description="Predicted category")
    confidence: float = Field(..., description="Prediction confidence (0-1)")
    probabilities: Dict[str, float] = Field(..., description="All category probabilities")
    explanation: Optional[Dict] = Field(None, description="SHAP explanation if requested")

class BatchResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[CategoryPrediction]
    processing_time: float
    total_transactions: int

class FeedbackRequest(BaseModel):
    """User feedback for model improvement"""
    transaction_text: str = Field(..., description="Original transaction text")
    predicted_category: str = Field(..., description="Model's prediction")
    correct_category: str = Field(..., description="User's correct category")
    user_id: Optional[str] = Field(None, description="Optional user identifier")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    categories: List[str]
    version: str

class TransactionAPI:
    """Main API class handling model operations"""
    
    def __init__(self):
        self.model_trainer: Optional[CategoryTrainer] = None
        self.feature_extractor: Optional[FeatureExtractor] = None
        self.explainer: Optional[SHAPExplainer] = None
        self.categories: List[str] = []
        self.feedback_storage = []
        self.model_loaded = False
        
    async def load_model(self, model_path: str):
        """Load trained model and components"""
        try:
            logger.info(f"Loading model from {model_path}")
            
            # Load model configuration
            config_path = Path(model_path) / "config.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
                self.categories = config.get('categories', [])
            
            # Initialize model
            model = TransactionCategorizer(
                num_categories=len(self.categories),
                use_engineered_features=True
            )
            
            # Load model weights
            model_weights_path = Path(model_path) / "pytorch_model.bin"
            if model_weights_path.exists():
                model.load_state_dict(torch.load(model_weights_path, map_location='cpu'))
            
            # Initialize trainer
            self.model_trainer = CategoryTrainer(
                model=model,
                category_names=self.categories
            )
            
            # Initialize feature extractor and explainer
            self.feature_extractor = FeatureExtractor()
            self.explainer = SHAPExplainer(self.model_trainer)
            
            self.model_loaded = True
            logger.info(f"Model loaded successfully with {len(self.categories)} categories")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise e
    
    async def predict_single(self, request: TransactionRequest) -> CategoryPrediction:
        """Predict category for single transaction"""
        if not self.model_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        try:
            # Extract engineered features if additional data provided
            engineered_features = None
            if request.amount is not None or request.timestamp is not None:
                kwargs = {}
                if request.amount is not None:
                    kwargs['amount'] = request.amount
                if request.timestamp is not None:
                    kwargs['timestamp'] = request.timestamp
                    
                engineered_features = self.feature_extractor.extract_features(
                    request.transaction_text, **kwargs
                )
            
            # Make prediction
            prediction = self.model_trainer.predict(
                transaction_text=request.transaction_text,
                engineered_features=engineered_features,
                return_probabilities=True
            )
            
            # Get explanation if requested
            explanation = None
            if request.return_explanation:
                explanation = await self.explainer.explain_prediction(
                    request.transaction_text
                )
            
            return CategoryPrediction(
                category=prediction['category'],
                confidence=prediction['confidence'],
                probabilities=prediction['probabilities'],
                explanation=explanation
            )
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    async def predict_batch(self, request: BatchRequest) -> BatchResponse:
        """Predict categories for batch of transactions"""
        if not self.model_loaded:
            raise HTTPException(status_code=503, detail="Model not loaded")
            
        start_time = datetime.now()
        
        try:
            # Extract transaction texts
            texts = [txn.transaction_text for txn in request.transactions]
            
            # Batch prediction
            predictions = self.model_trainer.batch_predict(
                texts, batch_size=request.batch_size
            )
            
            # Format responses
            formatted_predictions = []
            for i, pred in enumerate(predictions):
                # Get explanation if requested
                explanation = None
                if request.transactions[i].return_explanation:
                    explanation = await self.explainer.explain_prediction(pred['text'])
                
                formatted_predictions.append(CategoryPrediction(
                    category=pred['category'],
                    confidence=pred['confidence'],
                    probabilities={
                        cat: prob for cat, prob in 
                        zip(self.categories, torch.softmax(
                            torch.tensor([pred['predicted_class']]), dim=0
                        ).numpy())
                    },
                    explanation=explanation
                ))
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return BatchResponse(
                predictions=formatted_predictions,
                processing_time=processing_time,
                total_transactions=len(request.transactions)
            )
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise HTTPException(
                status_code=500, 
                detail=f"Batch prediction failed: {str(e)}"
            )
    
    async def record_feedback(self, feedback: FeedbackRequest):
        """Record user feedback for model improvement"""
        try:
            # Store feedback
            feedback_record = {
                "transaction_text": feedback.transaction_text,
                "predicted_category": feedback.predicted_category,
                "correct_category": feedback.correct_category,
                "user_id": feedback.user_id,
                "timestamp": datetime.now().isoformat()
            }
            
            self.feedback_storage.append(feedback_record)
            
            # Update feature extractor with feedback
            if self.feature_extractor:
                self.feature_extractor.update_feedback(
                    feedback.transaction_text,
                    feedback.correct_category
                )
            
            logger.info(f"Recorded feedback: {feedback.correct_category} for '{feedback.transaction_text}'")
            
        except Exception as e:
            logger.error(f"Failed to record feedback: {e}")
            raise HTTPException(status_code=500, detail="Failed to record feedback")
    
    def get_health(self) -> HealthResponse:
        """Get service health status"""
        return HealthResponse(
            status="healthy" if self.model_loaded else "unhealthy",
            model_loaded=self.model_loaded,
            categories=self.categories,
            version="1.0.0"
        )
    
    async def get_feedback_summary(self) -> Dict:
        """Get summary of collected feedback"""
        if not self.feedback_storage:
            return {"total_feedback": 0, "recent_feedback": []}
        
        # Get recent feedback (last 50)
        recent = self.feedback_storage[-50:]
        
        # Calculate accuracy of recent predictions
        correct_predictions = sum(
            1 for f in recent 
            if f["predicted_category"] == f["correct_category"]
        )
        
        return {
            "total_feedback": len(self.feedback_storage),
            "recent_feedback": len(recent),
            "recent_accuracy": correct_predictions / len(recent) if recent else 0,
            "categories_corrected": list(set(f["correct_category"] for f in recent)),
            "last_updated": recent[-1]["timestamp"] if recent else None
        }

# Initialize API
api = TransactionAPI()
app = FastAPI(
    title="AI Transaction Categorizer",
    description="Lightweight AI service for intelligent transaction categorization",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Routes

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    model_path = "models/transaction_categorizer"  # Configure as needed
    try:
        await api.load_model(model_path)
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return api.get_health()

@app.post("/categorize", response_model=CategoryPrediction)
async def categorize_transaction(request: TransactionRequest):
    """
    Categorize a single transaction
    
    - **transaction_text**: The transaction description text
    - **amount**: Optional transaction amount
    - **timestamp**: Optional transaction timestamp
    - **return_explanation**: Whether to include SHAP explanation
    """
    return await api.predict_single(request)

@app.post("/categorize/batch", response_model=BatchResponse)
async def categorize_batch(request: BatchRequest):
    """
    Categorize multiple transactions in batch
    
    - **transactions**: List of transaction requests
    - **batch_size**: Batch processing size for efficiency
    """
    return await api.predict_batch(request)

@app.post("/feedback")
async def submit_feedback(feedback: FeedbackRequest):
    """
    Submit user feedback to improve the model
    
    - **transaction_text**: Original transaction text
    - **predicted_category**: What the model predicted
    - **correct_category**: The correct category according to user
    - **user_id**: Optional user identifier
    """
    await api.record_feedback(feedback)
    return {"message": "Feedback recorded successfully"}

@app.get("/feedback/summary")
async def get_feedback_summary():
    """Get summary of collected user feedback"""
    return await api.get_feedback_summary()

@app.get("/categories")
async def get_categories():
    """Get list of available categories"""
    if not api.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"categories": api.categories}

@app.post("/reload-model")
async def reload_model(model_path: str = "models/transaction_categorizer"):
    """Reload model from specified path"""
    try:
        await api.load_model(model_path)
        return {"message": "Model reloaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")

# Development and testing endpoints

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "AI Transaction Categorizer API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "categorize_url": "/categorize"
    }

if __name__ == "__main__":
    # Configuration for development
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )