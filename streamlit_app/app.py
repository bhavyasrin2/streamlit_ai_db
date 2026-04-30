import streamlit as st
import psycopg2
import pandas as pd
import requests
import json
import ast

st.title("🧠 AI News Dashboard")

# -----------------------------
# DB CONNECTION
# -----------------------------
conn = psycopg2.connect(
    host="db",
    database="ai_news",
    user="postgres",
    password="postgres"
)

# -----------------------------
# SHOW LAST 5 SAVED NEWS
# -----------------------------
st.header("📌 Last 5 Saved AI News")

query = """
SELECT title, url, summary, created_at 
FROM news 
ORDER BY created_at DESC 
LIMIT 5
"""

df = pd.read_sql(query, conn)

for i, row in df.iterrows():

    st.subheader(row["title"])
    st.write(f"[🔗 Read Source]({row['url']})")

    summary_list = row["summary"]

        # Convert string list to Python list
    if isinstance(summary_list, str):
            try:
                summary_list = ast.literal_eval(summary_list)
            except:
                summary_list = [summary_list]

    for point in summary_list:
            st.markdown(f"- {point}")

    # try:
    #     summary_list = ast.literal_eval(row["summary"])
    # except:
    #     summary_list = [row["summary"]]

    # st.write("**Summary:**")

    # for item in summary_list:
    #     st.markdown(f"- {item}")

    st.divider()


# -----------------------------
# READ MORE UPDATES BUTTON
# -----------------------------
st.header("🚀 Fetch Latest AI News")

if st.button("Read More Updates"):

    with st.spinner("Fetching latest AI news..."):

        response = requests.get("http://backend:8000/ai-news")

        if response.status_code == 200:

            news_data = response.json()

            st.session_state["latest_news"] = news_data["data"]

            st.success("Latest news fetched!")

        else:
            st.error("Failed to fetch news")


# -----------------------------
# DISPLAY FETCHED NEWS (with per-article Save button)
# -----------------------------
if "latest_news" in st.session_state:

    st.header("🆕 Latest AI Updates")

    # Track which articles have already been saved this session
    if "saved_articles" not in st.session_state:
        st.session_state["saved_articles"] = set()

    for idx, item in enumerate(st.session_state["latest_news"]):

        st.subheader(item["title"])

        st.write(f"[🔗 Read Source]({item['url']})")

        st.write("**Summary:**")

        summary_list = item["summary"]

        # Convert string list to Python list
        if isinstance(summary_list, str):
            try:
                summary_list = ast.literal_eval(summary_list)
            except:
                summary_list = [summary_list]

        for point in summary_list:
            st.markdown(f"- {point}")

        # Individual save button for this article
        article_key = item.get("url", str(idx))
        if article_key in st.session_state["saved_articles"]:
            st.success("✅ Already saved")
        else:
            if st.button(f"💾 Save this article", key=f"save_{idx}"):
                response = requests.post(
                    "http://backend:8000/save-news",
                    json=[item]          # send only this one article
                )
                if response.status_code == 200:
                    st.session_state["saved_articles"].add(article_key)
                    st.success("Saved!")
                else:
                    st.error("Error saving article")

        st.divider()