from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from db import save_news
# from agent_models import fetch_ai_news
# from manual_model import fetch_ai_news 
from langgraph_model import fetch_ai_news
from fastapi.middleware.cors import CORSMiddleware



app = FastAPI()

orgin = ["*"]
# Add CORS middleware to allow all origins, methods and headers
# The "allow_origins" parameter specifies the origins that are allowed to make requests
# The "allow_credentials" parameter specifies whether credentials are supported
# The "allow_methods" parameter specifies the HTTP methods that are allowed
# The "allow_headers" parameter specifies the HTTP headers that are allowed
app.add_middleware(
    CORSMiddleware,
    allow_origins=orgin,  # Allow all origins
    allow_credentials=True,  # Allow credentials
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"]  # Allow all HTTP headers
)



class News(BaseModel):
    title:str
    url:str
    summary:List[str]

@app.get("/ai-news")
def get_ai_news():

    news = fetch_ai_news()

    return {
        "status": "success",
        "total_articles": len(news),
        "data": news
    }

@app.post("/save-news")
def save_news_api(news: List[News]):

    save_news(news)

    return {"status":"saved"}