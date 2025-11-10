from airflow import DAG
from airflow.decorators import task
from datetime import datetime, timedelta
import pandas as pd

PROJECT_ID = "ba882-qstba-group7-fall2025"
BUCKET_NAME = "apidatabase"
COMMENTS_PREFIX = "youtube/comments"
TOPIC_PREFIX = "youtube/topics"

default_args = {"owner": "ran", "retries": 1, "retry_delay": timedelta(minutes=5)}

with DAG(
    dag_id="youtube_topic_daily",
    schedule="@daily",
    start_date=datetime(2025, 10, 1),
    catchup=True,
    max_active_runs=1,
    default_args=default_args,
    tags=["youtube","topic"],
) as dag:

    @task()
    def read_comments(ds=None):
        from google.cloud import storage
        from io import StringIO

        date_tag = ds.replace("-", "")
        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(BUCKET_NAME)

        # 按日期匹配当日文件
        blobs = list(bucket.list_blobs(prefix=f"{COMMENTS_PREFIX}/comments_"))
        candidates = [b for b in blobs if date_tag in b.name]
        if not candidates:
            raise FileNotFoundError(f"No comments csv for {date_tag}")
        # 若有多个文件 选择第一个
        blob = sorted(candidates, key=lambda x: x.name)[0]

        df = pd.read_csv(StringIO(blob.download_as_text()))
        # 仅保留必要列
        keep = [c for c in ["video_id","author","text","like_count","published_at"] if c in df.columns]
        df = df[keep].dropna(subset=["text"]).reset_index(drop=True)
        return df.to_json(orient="records")

    @task()
    def clean_and_sample(df_json, sample_size: int = 3000):
        import json, re, string
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize

        df = pd.DataFrame(json.loads(df_json))

        stop_words = set(stopwords.words("english"))
        punct = f"[{re.escape(string.punctuation)}]"

        def clean_text(t):
            t = str(t)
            t = re.sub(r"http\\S+", "", t)          # URLs
            t = re.sub(r"@\\S+", "", t)            # mentions
            t = re.sub(punct, " ", t)              # punctuation
            toks = [w.lower() for w in word_tokenize(t) if w.isalpha()]
            toks = [w for w in toks if w not in stop_words and len(w) > 1]
            return " ".join(toks)

        df["clean_text"] = df["text"].apply(clean_text)
        df = df[df["clean_text"].str.len() > 1].reset_index(drop=True)

        # 随机采样 3k（不足则全量）
        if len(df) > sample_size:
            df = df.sample(sample_size, random_state=42).reset_index(drop=True)

        return df.to_json(orient="records")

    @task()
    def embed_and_umap(df_json):
        import json
        import numpy as np
        from sentence_transformers import SentenceTransformer
        import umap

        df = pd.DataFrame(json.loads(df_json))
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(df["clean_text"].tolist(), normalize_embeddings=True, show_progress_bar=False)

        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        xy = reducer.fit_transform(embeddings)
        df["x"] = xy[:, 0]
        df["y"] = xy[:, 1]

        # 暂存嵌入向量的均值方差 便于质检 可选
        df["emb_norm"] = np.linalg.norm(embeddings, axis=1)
        return df.to_json(orient="records")

    @task()
    def topic_model(df_json, n_topics: int = 6):
        import json
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import NMF
        import numpy as np

        df = pd.DataFrame(json.loads(df_json))

        vec = TfidfVectorizer(max_features=5000, min_df=5)
        X = vec.fit_transform(df["clean_text"])

        nmf = NMF(n_components=n_topics, random_state=42, init="nndsvd", max_iter=400)
        W = nmf.fit_transform(X)
        H = nmf.components_
        vocab = vec.get_feature_names_out()

        # 提取每个主题的关键词
        topics = []
        for k, comp in enumerate(H):
            words = [vocab[i] for i in comp.argsort()[-10:][::-1]]
            topics.append({"topic_id": k, "keywords": ", ".join(words)})

        df["topic"] = W.argmax(axis=1)
        df["topic_score"] = W.max(axis=1)

        result = {"topics": topics, "df": df.to_json(orient="records")}
        return result

    @task()
    def upload_result(result, ds=None):
        import json
        from google.cloud import storage

        date_tag = ds.replace("-", "")
        topics = pd.DataFrame(result["topics"])
        df = pd.DataFrame(json.loads(result["df"]))

        client = storage.Client(project=PROJECT_ID)
        bucket = client.bucket(BUCKET_NAME)

        bucket.blob(f"{TOPIC_PREFIX}/topics_{date_tag}.csv") \
              .upload_from_string(topics.to_csv(index=False), "text/csv")

        # 保存降维坐标与主题标签 便于可视化
        out_cols = [c for c in ["video_id","author","like_count","published_at","clean_text","x","y","topic","topic_score","emb_norm"] if c in df.columns]
        bucket.blob(f"{TOPIC_PREFIX}/embeddings_{date_tag}.csv") \
              .upload_from_string(df[out_cols].to_csv(index=False), "text/csv")

    raw = read_comments()
    cleaned = clean_and_sample(raw)
    embedded = embed_and_umap(cleaned)
    modeled = topic_model(embedded)
    upload_result(modeled)
