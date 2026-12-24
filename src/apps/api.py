import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from config.settings import settings
from src.core.engine import CustomGPTModel
from src.services.tokenizer import CharacterTokenizer

app = FastAPI(
    title="Custom LLM Inference Service",
    description="A production microservice API serving our custom from-scratch Transformer model.",
    version="1.0.0"
)

model = None
tokenizer = None
WEIGHTS_PATH = settings.WEIGHTS_PATH  

class GenerationRequest(BaseModel):
    prompt: str = Field(..., description="The seed text sequence to kick off prediction context.")
    max_tokens: int = Field(100, ge=1, le=500, description="Maximum number of character tokens to generate dynamically.")

class GenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    total_tokens: int

@app.on_event("startup")
def load_model_state():
    """ Runs on service startup to deserialize model architecture parameters and load weights onto hardware """
    global model, tokenizer
    
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found at '{WEIGHTS_PATH}'. "
            f"Please ensure you run your training pipeline to save weights prior to starting the API layer."
        )
        
    print(f"Loading custom model checkpoints from: {WEIGHTS_PATH}")
    checkpoint = torch.load(WEIGHTS_PATH, map_location=settings.DEVICE)
    
    
    vocab_size = checkpoint['vocab_size']
    chars = checkpoint['chars']
    
    
    dummy_text = "".join(chars)
    tokenizer = CharacterTokenizer(dummy_text)
    
    
    model = CustomGPTModel(vocab_size=vocab_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(settings.DEVICE)
    model.eval() 
    print("Model inference layer successfully online.")

@app.get("/health")
def health_check():
    """ Verifies microservice operational integrity and hardware availability """
    return {
        "status": "healthy",
        "device": settings.DEVICE,
        "model_loaded": model is not None
    }

@app.post("/generate", response_model=GenerationResponse)
def generate_text(payload: GenerationRequest):
    """ Auto-regressive generation endpoint accepting context seeds to execute matrix sequence calculations """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Inference engine components are uninitialized.")
        
    try:
        # 1. Map raw input string to integers
        encoded_prompt = tokenizer.encode(payload.prompt)
        
        # Fallback handle if user provides completely unseen characters outside the original corpus vocabulary map
        if not encoded_prompt:
            # Seed with zero token matrix index context if input text yields empty tokens
            encoded_prompt = [0]
            
        # 2. Reshape into an input matrix batch tensor layout: (1, context_len)
        input_tensor = torch.tensor([encoded_prompt], dtype=torch.long, device=settings.DEVICE)
        
        # 3. Fire model calculations to extend the array token predictions auto-regressively
        with torch.no_grad():
            output_tokens = model.generate(input_tensor, max_new_tokens=payload.max_tokens)
            
        # 4. Extract target sequence and decode to raw text string format
        decoded_output = tokenizer.decode(output_tokens[0].tolist())
        
        return GenerationResponse(
            prompt=payload.prompt,
            generated_text=decoded_output,
            total_tokens=len(output_tokens[0])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failure: {str(e)}")