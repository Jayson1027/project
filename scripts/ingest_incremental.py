# scripts/ingest_incremental.py
"""把 FOMC CSV 中 Qdrant 還沒有的聲明與會議紀錄補進去（增量匯入）。

- 切塊與向量化方式與 ingest_from_csv_url.py 相同（400 字元、重疊 80、bge-small-en-v1.5）。
- 以（日期, 類型）判斷文件是否已存在，例如同一天的 Statement 已匯入、Minute 還沒有，也會補上。
- 新區塊的編號接在現有最大編號之後，且同一份文件的區塊編號連續：
  FedRetriever 依編號 ±1 找相鄰區塊，StateTracker 依編號順序拼回全文。
- 預設只列出缺少的文件，加上 --apply 才會實際上傳。

用法：
    python scripts/ingest_incremental.py            # 只檢查
    python scripts/ingest_incremental.py --apply    # 檢查後上傳
"""
import argparse
import os
from datetime import date, timedelta

import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import DatetimeRange, Direction, FieldCondition, Filter, OrderBy, PointStruct

COLLECTION_NAME = "project"
CSV_URL = "https://raw.githubusercontent.com/vtasca/fed-statement-scraping/master/communications.csv"
TYPE_ORDER = {"Statement": 0, "Minute": 1}  # 同一天先放聲明、再放會議紀錄


def latest_date(client: QdrantClient) -> str:
    points, _ = client.scroll(COLLECTION_NAME, limit=1, with_payload=["date"], with_vectors=False,
                              order_by=OrderBy(key="date", direction=Direction.DESC))
    if not points:
        raise RuntimeError("Qdrant 沒有資料，請先用 ingest_from_csv_url.py 完整匯入")
    return points[0].payload["date"]


def existing_docs(client: QdrantClient, since: str) -> set[tuple[str, str]]:
    """Qdrant 中日期 >= since 的所有（日期, 類型）。"""
    docs, offset = set(), None
    while True:
        points, offset = client.scroll(
            COLLECTION_NAME,
            scroll_filter=Filter(must=[FieldCondition(key="date", range=DatetimeRange(gte=since))]),
            limit=256, offset=offset, with_payload=["date", "type"], with_vectors=False,
        )
        docs.update((p.payload["date"], p.payload["type"]) for p in points)
        if offset is None:
            return docs


def next_point_id(client: QdrantClient) -> int:
    """現有編號為 0..N-1 的連續整數，下一個編號就是 N；確認 N-1 存在、N 不存在。"""
    count = client.count(COLLECTION_NAME, exact=True).count
    found = {p.id for p in client.retrieve(COLLECTION_NAME, ids=[count - 1, count], with_payload=False)}
    if found != {count - 1}:
        raise RuntimeError(f"Qdrant 的編號不是 0..{count - 1} 的連續整數，為避免覆蓋既有資料，停止匯入")
    return count


def main():
    parser = argparse.ArgumentParser(description="把 Qdrant 缺少的 FOMC 文件補進去")
    parser.add_argument("--apply", action="store_true", help="實際上傳；未加時只列出缺少的文件")
    parser.add_argument("--lookback-days", type=int, default=180,
                        help="從 Qdrant 最新日期往前檢查幾天（預設 180）")
    args = parser.parse_args()

    load_dotenv()
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)

    newest = latest_date(client)
    since = (date.fromisoformat(newest[:10]) - timedelta(days=args.lookback_days)).isoformat()
    have = existing_docs(client, since)
    print(f"Qdrant 最新文件日期：{newest}；檢查 {since} 之後的文件，Qdrant 已有 {len(have)} 份")

    df = pd.read_csv(CSV_URL)
    df["Date"] = df["Date"].astype(str)
    df["Type"] = df["Type"].astype(str)
    df["Text"] = df["Text"].fillna("").astype(str)
    df = df[(df["Date"] >= since) & (df["Text"].str.len() >= 50)]
    df = df.drop_duplicates(subset=["Date", "Type"], keep="first")
    missing = df[[(d, t) not in have for d, t in zip(df["Date"], df["Type"])]]
    missing = (missing.assign(_order=missing["Type"].map(TYPE_ORDER).fillna(9))
               .sort_values(["Date", "_order"]).drop(columns="_order"))

    if missing.empty:
        print("沒有缺少的文件，Qdrant 已是最新。")
        return
    print(f"CSV 中有 {len(missing)} 份文件 Qdrant 沒有：")
    for _, row in missing.iterrows():
        print(f"  - {row['Date']}｜{row['Type']}（{len(row['Text'])} 字元）")
    if not args.apply:
        print("目前只檢查，加上 --apply 才會上傳。")
        return

    # 只有上傳時才需要向量化與切塊套件，只檢查時不必安裝
    from fastembed import TextEmbedding
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    point_id = next_point_id(client)
    first_id = point_id

    points = []
    for _, row in missing.iterrows():
        chunks = splitter.split_text(row["Text"])
        for chunk, vector in zip(chunks, embedder.embed(chunks)):
            points.append(PointStruct(id=point_id, vector=vector.tolist(),
                                      payload={"date": row["Date"], "type": row["Type"], "content": chunk}))
            point_id += 1
        print(f"  {row['Date']}｜{row['Type']}：{len(chunks)} 個區塊")

    for i in range(0, len(points), 50):
        client.upsert(COLLECTION_NAME, points=points[i:i + 50])
    print(f"已上傳 {len(points)} 個區塊（編號 {first_id}～{point_id - 1}）。")


if __name__ == "__main__":
    main()
