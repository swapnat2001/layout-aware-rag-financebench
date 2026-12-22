import chromadb
import pandas as pd
import streamlit as st

CHROMA_DIR = "data/chroma_db"
COLLECTION_NAME = "financebench_docling"

st.set_page_config(page_title="ChromaDB Local Inspector", layout="wide")
st.title("ChromaDB Local Inspector")

try:
  client = chromadb.PersistentClient(path=CHROMA_DIR)
  collections = [c.name for c in client.list_collections()]
except Exception as e:
  st.error(f"Could not open ChromaDB at `{CHROMA_DIR}`: {e}")
  st.stop()

if not collections:
  st.warning(
      f"No collections found in `{CHROMA_DIR}`. Run `python"
      " 06_build_full_index.py` first."
  )
  st.stop()

selected_col = st.sidebar.selectbox(
    "Collection",
    collections,
    index=(
        collections.index(COLLECTION_NAME)
        if COLLECTION_NAME in collections
        else 0
    ),
)
col = client.get_collection(name=selected_col)

total = col.count()
st.sidebar.metric("Total Vectors", total)

limit = st.sidebar.slider("Rows to load", 10, min(max(total, 10), 500), 50)
page_filter = st.sidebar.text_input("Filter by Page No (optional)")
type_filter = st.sidebar.selectbox(
    "Filter by Chunk Type", ["All", "table", "narrative"]
)

where = {}
if page_filter.strip().isdigit():
  where["page_no"] = int(page_filter.strip())
if type_filter != "All":
  where["chunk_type"] = type_filter

data = col.get(
    limit=limit,
    where=where if where else None,
    include=["documents", "metadatas", "embeddings"],
)

if not data["ids"]:
  st.info("No matching chunks found.")
  st.stop()

rows = []
for i, cid in enumerate(data["ids"]):
  meta = data["metadatas"][i] or {}
  doc = data["documents"][i] or ""
  emb = data["embeddings"][i] if data["embeddings"] is not None else []
  rows.append({
      "chunk_id": cid,
      "page_no": meta.get("page_no"),
      "chunk_type": meta.get("chunk_type"),
      "section_header": meta.get("section_header"),
      "dims": len(emb),
      "preview": doc[:140].replace("\n", " "),
  })

st.subheader(f"Showing {len(rows)} of {total} chunks in `{selected_col}`")
st.dataframe(pd.DataFrame(rows), use_container_width=True)

st.subheader("Inspect a Single Chunk & Embedding")
chosen_id = st.selectbox("Select Chunk ID", data["ids"])
idx = data["ids"].index(chosen_id)
st.json(data["metadatas"][idx])
st.text_area("Document Text", data["documents"][idx], height=220)
emb = data["embeddings"][idx]
st.write(f"**Embedding dimensions:** {len(emb)}")
st.write("**First 15 values:**", [round(float(x), 5) for x in emb[:15]])