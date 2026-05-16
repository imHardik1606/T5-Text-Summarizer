from fastapi import FastAPI, Request
from pydantic import BaseModel 
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
from fastapi.templating import Jinja2Templates # UI
from fastapi.responses import HTMLResponse 
from fastapi.staticfiles import StaticFiles

# initialize our fastapi app
app = FastAPI(title="Text Summarizer", description="Text Summarization using T5", version="1.0")

# Load model & Tokenizer
model = T5ForConditionalGeneration.from_pretrained('./saved_summary_model')
tokenizer = T5Tokenizer.from_pretrained('./saved_summary_model')

# device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else: 
    device = torch.device("cpu")

model.to(device)

# templating
templates = Jinja2Templates(directory=".")

# Input Schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str

# clean data
def clean_data(text):
    text = re.sub(r"\r\n", " ", text) # lines
    text = re.sub(r"\s+", " ", text) # spaces
    text = re.sub(r"<.*>?", " ", text) # HTML tags
    text = text.strip().lower() # trailing space + lowercase
    return text

# generate summary
def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue) # clean dialogue
    #tokenize
    inputs = tokenizer(
        dialogue,
        padding = "max_length",
        max_length = 512,
        truncation = True,
        return_tensors = "pt" # Return Pytorch tensors
    ).to(device)
    
    # generate summary => (tokens ids)
    model.to(device)
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4, # Generate 4 different outputs and returns the best one
        early_stopping=True # Returns best output
    )
    
    # token id => Text (decode)
    summary = tokenizer.decode(targets[0], skip_special_tokens=True)

    # return text summary
    return summary

# API Endpoints

# Home Page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

# Summarization Endpoint
@app.post("/summarize")
def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}