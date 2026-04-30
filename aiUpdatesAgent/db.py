import psycopg2
import json

conn = psycopg2.connect(
    host="db",
    database="ai_news",
    user="postgres",
    password="postgres"
)

cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS news (
    id SERIAL PRIMARY KEY,
    title TEXT,
    url TEXT UNIQUE,
    summary JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()


def save_news(news):

    cur = conn.cursor()

    for item in news:

        cur.execute(
        """
        INSERT INTO news (title, url, summary)
        VALUES (%s, %s, %s)

        ON CONFLICT (url)
        DO UPDATE SET
            title = EXCLUDED.title,
            summary = EXCLUDED.summary,
            created_at = CURRENT_TIMESTAMP
        """,
        (item.title, item.url, json.dumps(item.summary))
        )

    conn.commit()