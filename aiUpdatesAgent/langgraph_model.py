"""
LangGraph AI News Agent — Bulk Pipeline Architecture
═════════════════════════════════════════════════════
Each node operates on the *full list*, not one article at a time.
All control flow (retry / re-dedup / stop at 5) lives in
conditional edges — this is the LangGraph way.

Graph:
  search_ai_news
    └─► deduplicate
          ├─(len < 5)──────────────────────────────► search_ai_news  (append & re-dedup)
          └─(len ≥ 5)──► clean_content
                            └─► summarize_articles
                                  ├─(len < 5)──────► search_ai_news  (append & re-dedup)
                                  └─(len ≥ 5)──► recommend_learning
                                                    └─► format_output → END
"""

from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model_name="meta-llama/llama-4-scout-17b-16e-instruct",
    temperature=0,
    api_key=GROQ_API_KEY,
)

search_tool = TavilySearch(
    max_results=10,
    search_depth="advanced",
    include_raw_content=True,
)

MAX_RETRIES = 3   # maximum extra searches before giving up


# ═══════════════════════════════════════════════════════════════════════════
# State Schema
# ═══════════════════════════════════════════════════════════════════════════
class GraphState(TypedDict):
    search_results: List[Dict[str, Any]]   # [{title, url, raw_content, refined_content?}]
    summaries:      List[Dict[str, Any]]   # [{title, url, summary, refined_content}]
    final_output:   List[Dict[str, Any]]   # [{title, url, summary, learning_recommendation}]
    retry_count:    int                    # how many extra search rounds have been done


# ═══════════════════════════════════════════════════════════════════════════
# Pure helper functions
# ═══════════════════════════════════════════════════════════════════════════
def _titles_similar(a: str, b: str, threshold: float = 0.75) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


def _extract_json_object(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def clean_article_text(text: str) -> str:
    """Remove noise (images, bare URLs, social cruft) from raw article text."""
    # remove markdown images
    text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
    # remove markdown links but keep display text
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
    # remove bare URLs
    text = re.sub(r'http\S+', '', text)
    # remove mailto links
    text = re.sub(r'mailto:\S+', '', text)
    # remove social share sections
    text = re.sub(r'(Share|Follow Us|Subscribe).*', '', text, flags=re.IGNORECASE)
    # collapse repeated whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# Max characters of article text sent to the LLM per call (~4 000 chars ≈ ~1 000 tokens)
_MAX_CONTENT_CHARS = 4_000


def _call_summarize_llm(content: str):
    """
    Ask Groq to summarize content for AI developers.
    Returns a list[str] of bullet points, or the string "FALSE".
    Content is truncated to _MAX_CONTENT_CHARS to stay inside Groq's TPM limit.
    """
    # Truncate before building prompt to avoid 413 / rate-limit errors
    truncated = content[:_MAX_CONTENT_CHARS]  # type: ignore[index]
    prompt = f"""You are an AI news analyst for developers.

Summarize the following article into 3-5 short bullet points useful for AI developers.

Focus ONLY on facts stated in the article. Do NOT add any information not present in the article.

Focus on: AI model releases, AI tools/frameworks, company announcements, research breakthroughs, AI adoption.

If the article is NOT about AI developments, return exactly:
{{"summary":"FALSE"}}

Otherwise return strictly valid JSON:
{{"summary":["point1","point2","point3", ...]}}

Article:
{truncated}"""

    response = llm.invoke(prompt)

    parsed = _extract_json_object(response.content.strip())
    if parsed is None:
        return "FALSE"
    return parsed.get("summary", "FALSE")


def _tavily_search(query: str) -> list:
    """Run a Tavily search and return the raw results list."""
    raw = search_tool.invoke(query)
    if isinstance(raw, dict):
        return raw.get("results", [])
    return raw if isinstance(raw, list) else []


def _deduplicate(items: list) -> list:
    """
    Deduplicate a list of article dicts by exact URL and fuzzy title similarity.
    Returns a new list with duplicates removed.
    """
    seen_urls: set[str] = set()
    seen_titles: list[str] = []
    unique: list[dict] = []

    for item in items:
        url = item.get("url", "")
        title = item.get("title", "")

        if url in seen_urls:
            continue
        if any(_titles_similar(title, t) for t in seen_titles):
            continue

        seen_urls.add(url)
        seen_titles.append(title)
        unique.append(item)

    return unique


# ═══════════════════════════════════════════════════════════════════════════
# Node 1 — Search AI News
# ═══════════════════════════════════════════════════════════════════════════
def node_search_ai_news(state: GraphState) -> dict:
    """
    Fetch AI news from Tavily (max_results=10, include_raw_content=True).
    Keeps only items that have a non-null raw_content.
    APPENDS to existing search_results so retry rounds accumulate results.
    Bumps retry_count on every call after the first.
    """
    query = (
        "Latest Artificial Intelligence news 2026 including: "
        "AI model releases, OpenAI Google Meta AI updates, "
        "AI startups and funding, AI developer tools, "
        "machine learning breakthroughs"
    )
    raw_results = _tavily_search(query)

    # Keep only items with raw_content present and non-empty
    new_items = []
    for r in raw_results:
        raw_content = r.get("raw_content") or ""
        if raw_content.strip() and r.get("title") and r.get("url"):
            new_items.append({
                "title":       r["title"],
                "url":         r["url"],
                "raw_content": raw_content,
            })

    existing: List[Dict[str, Any]] = state["search_results"]
    retry_count: int = state["retry_count"]

    return {
        "search_results": existing + new_items,
        "retry_count":    retry_count + (1 if existing else 0),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Node 2 — Deduplicate
# ═══════════════════════════════════════════════════════════════════════════
def node_deduplicate(state: GraphState) -> dict:
    """
    Deduplicate the full search_results list by URL (exact) and title (fuzzy).
    Writes the deduplicated list back to search_results.
    """
    unique = _deduplicate(state["search_results"])
    return {"search_results": unique}


# ═══════════════════════════════════════════════════════════════════════════
# Node 3 — Clean Article Content
# ═══════════════════════════════════════════════════════════════════════════
def node_clean_content(state: GraphState) -> dict:
    """
    Run clean_article_text() on every article's raw_content.
    Stores the result as refined_content on each item.
    """
    cleaned = []
    for item in state["search_results"]:
        entry = dict(item)
        entry["refined_content"] = clean_article_text(item.get("raw_content", ""))
        cleaned.append(entry)
    return {"search_results": cleaned}


# ═══════════════════════════════════════════════════════════════════════════
# Node 4 — Summarize Articles
# ═══════════════════════════════════════════════════════════════════════════
def node_summarize_articles(state: GraphState) -> dict:
    """
    Summarize each article using its refined_content.
    Drops articles where the LLM returns FALSE.
    Already-accepted articles (in summaries) are skipped to avoid re-processing.

    Appends new valid summaries to the existing summaries list so that
    retry rounds accumulate results.
    """
    existing_summaries: List[Dict[str, Any]] = state["summaries"]
    accepted_urls = {s["url"] for s in existing_summaries}

    new_summaries = []
    for item in state["search_results"]:
        # Stop early once we have 5 accepted articles — no need to call the LLM more
        if len(existing_summaries) + len(new_summaries) >= 5:
            break

        if item["url"] in accepted_urls:
            continue  # already accepted in a previous round

        # Truncate content — _call_summarize_llm also truncates, but being
        # explicit here makes the limit visible at the call site.
        content = (item.get("refined_content") or item.get("raw_content", ""))[:_MAX_CONTENT_CHARS]
        summary = _call_summarize_llm(content)

        if summary == "FALSE" or not isinstance(summary, list):
            continue  # skip non-AI articles

        new_summaries.append({
            "title":           item["title"],
            "url":             item["url"],
            "summary":         summary,
            "refined_content": item.get("refined_content", ""),
        })

    return {"summaries": existing_summaries + new_summaries}


# ═══════════════════════════════════════════════════════════════════════════
# Node 5 — Recommend Learning
# ═══════════════════════════════════════════════════════════════════════════
def node_recommend_learning(state: GraphState) -> dict:
    """
    For each accepted article, ask the LLM whether it can teach an AI developer
    a new skill. Uses refined_content for richer context.
    Adds learning_recommendation (str) to each summary entry.
    Takes only the first 5 summaries.
    """
    updated = []

    for item in state["summaries"][:5]:  # type: ignore[index]
        prompt = f"""You are an AI learning advisor for developers.

Based on the article below, decide if it helps an AI developer learn or improve skills
(e.g., new frameworks, training techniques, prompt engineering, MLOps, new APIs, research).

Title: {item["title"]}
Summary: {json.dumps(item["summary"])}
Article excerpt: {item.get("refined_content", "")[:800]}

If useful for learning, respond ONLY with:
{{"recommendation": "1-2 sentence tip on what an AI developer can learn."}}

If NOT useful (e.g., funding news, market reports, politics), respond ONLY with:
{{"recommendation": ""}}

Respond with ONLY the JSON."""

        response = llm.invoke(prompt)
        parsed = _extract_json_object(response.content.strip())

        entry = dict(item)
        entry["learning_recommendation"] = (
            parsed.get("recommendation", "") if parsed else ""
        )
        updated.append(entry)

    return {"summaries": updated}


# ═══════════════════════════════════════════════════════════════════════════
# Node 6 — Format Output
# ═══════════════════════════════════════════════════════════════════════════
def node_format_output(state: GraphState) -> dict:
    """
    Produce the final clean output list.
    Strips raw_content and refined_content — internal use only.
    Returns title, url, summary, learning_recommendation for each article.
    """
    final = [
        {
            "title":                 s["title"],
            "url":                   s["url"],
            "summary":               s["summary"],
            # "learning_recommendation": s.get("learning_recommendation", ""),
        }
        for s in state["summaries"]
    ]
    return {"final_output": final}


# ═══════════════════════════════════════════════════════════════════════════
# Routing Functions  ← ALL control flow lives here, not in nodes
# ═══════════════════════════════════════════════════════════════════════════
def route_after_dedup(state: GraphState) -> str:
    """
    After deduplication:
      - If fewer than 5 unique articles with raw_content → re-search (unless retries exhausted)
      - Otherwise → clean content
    """
    count = len(state["search_results"])
    retries: int = state["retry_count"]

    if count < 5 and retries < MAX_RETRIES:
        return "search_ai_news"   # retry: append more results
    return "clean_content"        # enough results → proceed


def route_after_summarize(state: GraphState) -> str:
    """
    After summarization:
      - If fewer than 5 valid summaries → re-search (unless retries exhausted)
      - Otherwise → recommend learning
    """
    count = len(state["summaries"])
    retries: int = state["retry_count"]

    if count < 5 and retries < MAX_RETRIES:
        return "search_ai_news"    # retry: more articles needed
    # return "recommend_learning"    # 5 or more collected → done
    return "format_output"


# ═══════════════════════════════════════════════════════════════════════════
# Build the Graph
# ═══════════════════════════════════════════════════════════════════════════
def _build_graph():
    graph = StateGraph(GraphState)

    # Register nodes
    graph.add_node("search_ai_news",      node_search_ai_news)
    graph.add_node("deduplicate",         node_deduplicate)
    graph.add_node("clean_content",       node_clean_content)
    graph.add_node("summarize_articles",  node_summarize_articles)
    graph.add_node("recommend_learning",  node_recommend_learning)
    graph.add_node("format_output",       node_format_output)

    # Fixed edges
    graph.set_entry_point("search_ai_news")
    graph.add_edge("search_ai_news",      "deduplicate")
    graph.add_edge("clean_content",       "summarize_articles")
    # graph.add_edge("recommend_learning",  "format_output")
    graph.add_edge("format_output",       END)

    # Conditional edges — all routing logic lives here
    graph.add_conditional_edges(
        "deduplicate", route_after_dedup,
        {
            "search_ai_news": "search_ai_news",
            "clean_content":  "clean_content",
        },
    )
    # graph.add_conditional_edges(
    #     "summarize_articles", route_after_summarize,
    #     {
    #         "search_ai_news":     "search_ai_news",
    #         "recommend_learning": "recommend_learning",
    #     },
    # )
    graph.add_conditional_edges(
        "summarize_articles", route_after_summarize,
        {
            "search_ai_news": "search_ai_news",
            "format_output": "format_output",
        },
    )

    return graph.compile()


# Module-level compiled graph
compiled_graph = _build_graph()


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════
def fetch_ai_news() -> list[dict]:
    """
    Run the LangGraph pipeline and return up to 5 AI news articles.

    Each dict contains:
        title                 : str
        url                   : str
        summary               : list[str]
        learning_recommendation: str  (empty string if not relevant)
    """
    initial_state: GraphState = {
        "search_results": [],
        "summaries":      [],
        "final_output":   [],
        "retry_count":    0,
    }

    result = compiled_graph.invoke(initial_state)
    return result.get("final_output", [])
