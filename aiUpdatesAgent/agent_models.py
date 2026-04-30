from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.tools import tool
import os
import re
import json

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# LLM
llm = ChatGroq(
    # model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        # model_name="llama-3.1-8b-instant",
        model_name="moonshotai/kimi-k2-instruct-0905",
#  model_name="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=GROQ_API_KEY,
)

# Search more results so filtering still leaves 5
search_tool = TavilySearch(
      max_results=5,
      search_depth="advanced"
)



@tool
def search_ai_news(query: str):
    """Search for latest AI news articles"""
    results = search_tool.invoke(query)
    return results["results"]


@tool
def summarize_article(content: str):
    """Summarize AI article into developer-friendly bullet points"""

    prompt = f"""
Summarize the article for AI developers.

Return JSON:
{{"summary":["point1","point2","point3", ...]}}

If not AI related return:
{{"summary":"FALSE"}}

Article:
{content}
"""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if not match:
        return "FALSE"

    try:
        parsed = json.loads(match.group(0))
        return parsed["summary"]
    except:
        return "FALSE"


@tool
def retry_article_search(title: str):
    """Retry search if article content missing"""

    retry_query = f"{title} artificial intelligence news"

    retry = search_tool.invoke(retry_query)

    if retry and "results" in retry:
        return retry["results"][0].get("content", "")

    return ""




tools = [search_ai_news, summarize_article, retry_article_search]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
You are an AI news researcher for AI developers.

Your job:
- search latest AI news
- summarize useful articles
- ignore non-AI articles


Strictly Return JSON Output:
[
{
"title":"",
"url":"",
"summary":["point1","point2","point3", ...]
}
]
""",
debug=True
)

def fetch_ai_news():

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Latest Artificial Intelligence news 2026 including: AI model releases ,OpenAI Google Meta AI updates ,AI startups and funding ,AI developer tools ,machine learning breakthroughs"}]}
    )

    # Agent output is usually inside messages
    output_text = result["messages"][-1].content

    match = re.search(r"\[.*\]", output_text, re.DOTALL)

    if not match:
        return []

    try:
        news = json.loads(match.group(0))
        return news
    except:
        return []


