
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
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
#  model_name="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=GROQ_API_KEY,
)

# Search more results so filtering still leaves 5
search_tool = TavilySearch(
    max_results=10,
    search_depth="advanced",
    include_raw_content=True
)




def summarize_with_llm(content):

    prompt = f"""
You are an AI news analyst for developers.

Summarize the following article into short bullet points useful for AI developers**.

Focus only on:
- AI model releases
- AI tools
- AI company announcements
- Research breakthroughs
- AI adoption in tech industry

If the article is NOT about AI developments return:

{{"summary":"FALSE"}}

Output strictly JSON:

{{"summary":["point1","point2","point3",...]}}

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


def retry_search(title):

    retry_query = f"{title} artificial intelligence AI news"

    retry = search_tool.invoke(retry_query)

    if retry and "results" in retry:
        return retry["results"][0].get("content", "")

    return ""


def fetch_ai_news():

    query = """
Latest Artificial Intelligence news 2026 including:
AI model releases
OpenAI Google Meta AI updates
AI startups and funding
AI developer tools
machine learning breakthroughs
"""

    results = search_tool.invoke(query)

    list_of_results = results["results"]

    summaries = []

    for item in list_of_results:

        if len(summaries) >= 5:
            break

        title = item.get("title")
        url = item.get("url")
        content = item.get("content")

        if not content:
            content = retry_search(title)

        if not content:
            continue

        summary = summarize_with_llm(content)

        if summary == "FALSE":

            new_content = retry_search(title)

            if new_content:
                summary = summarize_with_llm(new_content)

        if summary != "FALSE":

            summaries.append({
                "title": title,
                "url": url,
                "summary": summary
            })

    return summaries