import os, re, json, ast
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from fuzzywuzzy import fuzz
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
 
from openpyxl import load_workbook
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
 
# ---------------- NORMALIZE ----------------
# ---------------- FIXED NORMALIZATION ----------------
def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = text.replace("&amp;", "and")  # ✅ fix HTML encoded ampersands
    text = re.sub(r"&", "and", text)
    text = re.sub(r"\s+", " ", text)
    return text
 
 
# ---------------- FIXED FUZZY MATCH ----------------
def fuzzy_exact_match(query: str, df: pd.DataFrame, threshold: int = 90):  # ✅ lowered threshold
    best_row = None
    best_score = 0
    qn = normalize_text(query)
    for _, row in df.iterrows():
        candidate = normalize_text(row.get("activity name", ""))
        score = fuzz.ratio(qn, candidate)
        if score > best_score:
            best_score = score
            best_row = row
    if best_score >= threshold and best_row is not None:
        return {
            "activity": best_row.get("activity name"),
            "activity_code": best_row.get("activity code"),  # ✅ ADDED
            "division": best_row.get("division"),
            "group": best_row.get("group"),
            "class": best_row.get("class"),
            "isic_description": best_row.get("isic description"),
            "method": f"Fuzzy Exact Match ({best_score}%)",
            "score": int(best_score),
        }
    return None
 
# ---------------- JSON PARSING ----------------
def parse_json_like(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        candidate = m.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            try:
                return ast.literal_eval(candidate)
            except Exception:
                return {"llm_raw": text}
    return {"llm_raw": text}
 
 
# ---------------- CONFIG ----------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
 
VECTOR_STORE_DIR = "vectorstores"
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
 
SHEETS_ORDER = ["consolidated_sheet.xlsx"]
 
 
# ---------------- LOAD SHEETS ----------------
@st.cache_data
def load_sheets():
    dataframes = {}
    for sheet in SHEETS_ORDER:
        df = pd.read_excel(sheet, dtype=str)
        df.columns = [c.strip().lower() for c in df.columns]
        required_cols = {"activity name", "activity code", "class", "division", "group", "isic description"}  # ✅ ADDED activity code
        if not required_cols.issubset(set(df.columns)):
            raise ValueError(f"Sheet {sheet} must contain {required_cols}.")
        dataframes[sheet] = df
    return dataframes
 
 
# ---------------- VECTOR STORE ----------------
# ✅ Bump this whenever the metadata schema changes (e.g. new field added).
# This is the actual fix: a version file on disk is compared against this
# constant, and a mismatch forces a real rebuild instead of silently loading
# a stale FAISS index that's missing the new field.
VECTORSTORE_SCHEMA_VERSION = 3
METADATA_FIELDS = ["activity_code", "class", "division", "group", "isic_description"]
 
 
def _build_metadata(row: pd.Series) -> dict:
    return {
        "activity_code": str(row.get("activity code")),
        "class": str(row.get("class")),
        "division": str(row.get("division")),
        "group": str(row.get("group")),
        "isic_description": str(row.get("isic description")),
    }
 
 
def _vectorstore_paths(sheet_name: str):
    store_path = os.path.join(VECTOR_STORE_DIR, f"{sheet_name}_faiss")
    version_path = store_path + ".version"
    return store_path, version_path
 
 
def _read_stored_version(version_path: str):
    if os.path.exists(version_path):
        try:
            with open(version_path, "r") as f:
                return int(f.read().strip())
        except Exception:
            return None
    return None
 
 
def _write_stored_version(version_path: str, version: int):
    with open(version_path, "w") as f:
        f.write(str(version))
 
 
def _build_fresh_vectorstore(store_path: str, version_path: str, df: pd.DataFrame, embeddings):
    docs = [
        Document(
            page_content=str(row["activity name"]),
            metadata=_build_metadata(row),
        )
        for _, row in df.iterrows()
    ]
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(store_path)
    _write_stored_version(version_path, VECTORSTORE_SCHEMA_VERSION)
    return vectorstore
 
 
@st.cache_resource
def load_or_create_vectorstore(sheet_name: str, df: pd.DataFrame):
    store_path, version_path = _vectorstore_paths(sheet_name)
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
 
    stored_version = _read_stored_version(version_path)
    schema_is_current = stored_version == VECTORSTORE_SCHEMA_VERSION
 
    if os.path.exists(store_path) and schema_is_current:
        vectorstore = FAISS.load_local(store_path, embeddings, allow_dangerous_deserialization=True)
 
        # ✅ Defensive check: even if the version file matches, verify the
        # actual index really has the field populated (guards against a
        # version file that was written but the index wasn't, or manual
        # tampering). If any expected metadata field is missing on a sample
        # doc, force a rebuild instead of silently returning null forever.
        sample_docs = list(vectorstore.docstore._dict.values())[:5] if hasattr(vectorstore, "docstore") else []
        metadata_ok = all(
            all(field in d.metadata for field in METADATA_FIELDS)
            for d in sample_docs
        ) if sample_docs else True
 
        if metadata_ok:
            return vectorstore
 
    # ✅ Either no index exists, the schema version is stale, or the
    # metadata check failed — wipe and rebuild for real.
    if os.path.exists(store_path):
        shutil.rmtree(store_path, ignore_errors=True)
    if os.path.exists(version_path):
        os.remove(version_path)
 
    return _build_fresh_vectorstore(store_path, version_path, df, embeddings)
 
 
def force_rebuild_vectorstore(sheet_name: str, df: pd.DataFrame):
    """Explicitly wipe and rebuild a vector store on disk, bypassing the cache."""
    store_path, version_path = _vectorstore_paths(sheet_name)
    if os.path.exists(store_path):
        shutil.rmtree(store_path, ignore_errors=True)
    if os.path.exists(version_path):
        os.remove(version_path)
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    return _build_fresh_vectorstore(store_path, version_path, df, embeddings)
 
 
# ---------------- SEARCH LOGIC ----------------
def search_activity(query: str, dataframes: dict, vectorstores: dict, use_llm: bool = False):
    # 1) Fuzzy exact match
    for sheet in SHEETS_ORDER:
        df = dataframes[sheet]
        match = fuzzy_exact_match(query, df, threshold=95)
        if match:
            return {"source": sheet, "query": query, **match}
 
    # 2) Vector similarity search
    all_candidates = []
    for sheet in SHEETS_ORDER:
        docs = vectorstores[sheet].similarity_search(query, k=5)
        for d in docs:
            all_candidates.append({
                "query": query,
                "sheet": sheet,
                "activity": d.page_content,
                "activity_code": d.metadata.get("activity_code"),  # ✅ ADDED
                "division": d.metadata.get("division"),
                "group": d.metadata.get("group"),
                "class": d.metadata.get("class"),
                "isic_description": d.metadata.get("isic_description"),
            })
 
    if not use_llm:
        if all_candidates:
            best = all_candidates[0]
            return {"query": query, "source": best["sheet"], **best,  "method": "Vector (fast mode)"}
        return {"source": None, "activity": None, "activity_code": None, "class": None, "method": "No match"}  # ✅ ADDED
 
    # 3) LLM refinement
    llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=OPENAI_API_KEY, temperature=0)
    prompt = f"""
    You are given:
    - A user query (business activity name).
    - A list of candidate activities retrieved from a database (with sheet, activity, activity_code, division, group, class, and isic_description).
 
    Task:
    1. Pick the single best candidate ONLY from the list.
    2. Do not invent new activities. 
    3. Prefer semantic matches (e.g., "hydropanels" → "solar equipment trading").
    4. Return ONLY JSON with keys:
       query, sheet, activity, activity_code, division, group, class, isic_description, reason.
 
    User query: "{query}"
 
    Candidates: {all_candidates}
    """
    response = llm.invoke(prompt)
    parsed = parse_json_like(response.content)
 
    if isinstance(parsed, dict) and "activity" in parsed:
        return {
            "query": query,
            "source": parsed.get("sheet"),
            "activity": parsed.get("activity"),
            "activity_code": parsed.get("activity_code"),  # ✅ ADDED
            "division": parsed.get("division"),
            "group": parsed.get("group"),
            "class": parsed.get("class"),
            "isic_description": parsed.get("isic_description"),
            "method": "Vector + LLM",
            "reason": parsed.get("reason"),
            "llm_raw": response.content,
        }
 
    return {"source": None, "activity": None, "activity_code": None, "class": None, "method": "No match", "llm_raw": response.content}  # ✅ ADDED
 
 
def search_multiple_activities(queries, dataframes, vectorstores, use_llm=True, progress_callback=None):
    results = [None] * len(queries)
 
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_index = {
            executor.submit(search_activity, q.strip(), dataframes, vectorstores, use_llm): i
            for i, q in enumerate(queries) if q.strip()
        }
 
        for done, future in enumerate(as_completed(future_to_index)):
            idx = future_to_index[future]
            query = queries[idx]
            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = {"query": query, "error": str(e)}
 
            if progress_callback:
                progress_callback(done + 1, len(queries))
 
    return results
 
 
# ---------------- FIXED BATCH PROCESSOR ----------------
def process_activities_with_rag(input_file, output_file, dataframes, vectorstores, use_llm=True, batch_size=10):
    df_in = pd.read_excel(input_file, dtype=str)
    if "activity name" not in df_in.columns:
        st.error("❌ The uploaded Excel file must contain a column named **'Activity Name'**.")
        st.stop()
 
    activities = df_in["activity name"].dropna().tolist()
 
    st.write(f"🔍 Found {len(activities)} activities to process.")
    progress_text = st.empty()
    progress_bar = st.progress(0)
 
    all_results = []
 
    for i in range(0, len(activities), batch_size):
        batch = activities[i:i + batch_size]
 
        def update_progress(done, total):
            percent = int(((i + done) / len(activities)) * 100)
            progress_bar.progress(percent)
            progress_text.text(f"Processing batch {i//batch_size + 1}: {i + done}/{len(activities)} done...")
 
        rag_results = search_multiple_activities(
            batch, dataframes, vectorstores, use_llm=use_llm, progress_callback=update_progress
        )
 
        clean_batch = [b.replace('\xa0', ' ').strip() for b in batch]
 
        for r in rag_results:
            r["query"] = r["query"].replace('\xa0', ' ').strip()
 
 
        # ✅ Preserve original query order
        # ordered_results = sorted(rag_results, key=lambda x: batch.index(x["query"]))
 
        ordered_results = sorted(
            rag_results,
            key=lambda x: clean_batch.index(x["query"]) if x["query"] in clean_batch else len(clean_batch)
        )
 
        all_results.extend(ordered_results)
 
        # st.success(f"✅ Finished batch {i//batch_size + 1} ({min(i + batch_size, len(activities))}/{len(activities)})")
 
    # ✅ Write final combined results in correct order
    final_df = pd.DataFrame([{
        "Activity Name": res.get("query"),
        "Activity Code": res.get("activity_code"),  # ✅ ADDED
        "Division": res.get("division"),
        "Group": res.get("group"),
        "Class": res.get("class"),
        "ISIC Description": res.get("isic_description"),
    } for res in all_results])
 
    final_df.to_excel(output_file, index=False)
 
    progress_bar.progress(100)
    progress_text.text("✅ All batches completed!")
    st.write(f"📄 Results saved to `{output_file}`")
# ---------------- STREAMLIT APP ----------------
def main():
    st.title("Activity Code Finder (RAG)")
    st.write("Search activity codes from consolidated sheets. Supports multiple activities or batch uploads.")
 
    # ✅ Restore previous processed file if session is reloaded
    if "output_file" in st.session_state and st.session_state.output_file and os.path.exists(st.session_state.output_file):
        st.success("✅ Previously processed file found. You can download it below.")
        with open(st.session_state.output_file, "rb") as f:
            st.download_button(
                "⬇️ Download Results (Previous Session)",
                data=f,
                file_name="isic_mapped_sheet.xlsx",
            )
 
    try:
        dataframes = load_sheets()
    except Exception as e:
        st.error(f"Failed to load sheets: {e}")
        return
 
    vectorstores = {sheet: load_or_create_vectorstore(sheet, df) for sheet, df in dataframes.items()}
    # ---------------- UPDATE CONSOLIDATED SHEET ----------------
    st.sidebar.subheader("📁 Update Consolidated Sheet")
 
    new_sheet = st.sidebar.file_uploader("Upload new consolidated sheet (.xlsx)", type=["xlsx"])
 
    if new_sheet and st.sidebar.button("🔄 Replace and Rebuild"):
        try:
            # Remove old sheet
            old_path = "consolidated_sheet.xlsx"
            if os.path.exists(old_path):
                os.remove(old_path)
 
            # Save new uploaded sheet
            with open(old_path, "wb") as f:
                f.write(new_sheet.read())
 
            # Clear Streamlit cache
            st.cache_data.clear()
            st.cache_resource.clear()
 
            # ✅ REAL FIX: clearing st.cache_resource above only clears
            # Streamlit's in-memory reference to the vectorstore object —
            # it does NOT delete the FAISS index folder saved on disk at
            # vectorstores/<sheet>_faiss. Without wiping that folder,
            # load_or_create_vectorstore() would just reload the same
            # stale index again (missing new fields like activity_code).
            # So we explicitly delete the whole vectorstores directory here.
            if os.path.exists(VECTOR_STORE_DIR):
                shutil.rmtree(VECTOR_STORE_DIR, ignore_errors=True)
            os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
 
            st.sidebar.success("✅ Sheet replaced, cache cleared, and old vector index deleted.")
            st.sidebar.info("Rebuilding vector stores from scratch... please wait ⏳")
 
            # Progress elements
            progress_bar = st.sidebar.progress(0)
            progress_text = st.sidebar.empty()
 
            # Reload sheets and force-rebuild vectorstores (folder is gone, so
            # load_or_create_vectorstore will naturally rebuild fresh anyway,
            # but we call force_rebuild_vectorstore explicitly for clarity/safety)
            dataframes = load_sheets()
            total = len(dataframes)
            vectorstores = {}
 
            for i, (sheet, df) in enumerate(dataframes.items(), 1):
                vectorstores[sheet] = force_rebuild_vectorstore(sheet, df)
                percent = int((i / total) * 100)
                progress_bar.progress(percent)
                progress_text.text(f"Building vector store {i}/{total}...")
 
            progress_bar.progress(100)
            progress_text.text("✅ Rebuild complete!")
            st.sidebar.success("✅ Vector stores rebuilt successfully!")
 
        except Exception as e:
            st.sidebar.error(f"❌ Failed to rebuild: {e}")
 
    # ✅ Standalone manual rebuild button — use this any time results look
    # stale (e.g. a field like Activity Code returns null) without needing
    # to re-upload the sheet. Directly wipes and rebuilds the FAISS index.
    st.sidebar.markdown("---")
    if st.sidebar.button("🧹 Force Rebuild Vector Store (fix stale/null fields)"):
        try:
            st.cache_data.clear()
            st.cache_resource.clear()
            progress_bar = st.sidebar.progress(0)
            progress_text = st.sidebar.empty()
 
            dataframes = load_sheets()
            total = len(dataframes)
            vectorstores = {}
            for i, (sheet, df) in enumerate(dataframes.items(), 1):
                vectorstores[sheet] = force_rebuild_vectorstore(sheet, df)
                percent = int((i / total) * 100)
                progress_bar.progress(percent)
                progress_text.text(f"Rebuilding {i}/{total}...")
 
            progress_bar.progress(100)
            progress_text.text("✅ Force rebuild complete!")
            st.sidebar.success("✅ Vector store fully rebuilt from current sheet.")
        except Exception as e:
            st.sidebar.error(f"❌ Force rebuild failed: {e}")
 
    # Text search
    query = st.text_area("Enter one or multiple activities (each on a newline):")
    if st.button("Search") and query:
        queries = [q.strip() for q in re.split(r"[\n]", query) if q.strip()]
        results = search_multiple_activities(queries, dataframes, vectorstores, use_llm=True)
        for res in results:
            st.subheader(res.get("activity") or "No match")
            st.write("**Query:**", res.get("query"))
            st.write("**Activity Code:**", res.get("activity_code"))  # ✅ ADDED
            st.write("**Division:**", res.get("division"))
            st.write("**Group:**", res.get("group"))
            st.write("**Class (Code):**", res.get("class"))
            st.write("**ISIC Description:**", res.get("isic_description"))
            if res.get("score") is not None:
                st.write("**Score:**", res.get("score"))
            if res.get("reason"):
                st.write("**Reason:**", res.get("reason"))
 
    # File upload for batch
    st.subheader("📂 Batch Process Activities from Excel")
    uploaded = st.file_uploader("Upload Excel with a column named 'Activity Name'", type=["xlsx"])
 
    # Detect new file upload and clear previous session data
    if uploaded:
        if (
            "last_file" not in st.session_state
            or st.session_state.last_file != uploaded.name
        ):
            st.session_state.last_file = uploaded.name
            st.session_state.output_file = None
            st.session_state.input_file = None
            st.info("📁 New file detected — previous data cleared.")
 
    # Process the uploaded file
    if uploaded and st.button("Process File"):
        input_file = f"uploaded_{uploaded.name}"
        with open(input_file, "wb") as f:
            f.write(uploaded.read())
 
        output_file = f"processed_{uploaded.name.replace('.xlsx', '')}_result.xlsx"
 
        # ✅ Ensure fresh output file each time
        if os.path.exists(output_file):
            os.remove(output_file)
 
        st.session_state.input_file = input_file
        st.session_state.output_file = output_file
 
        process_activities_with_rag(
            input_file, output_file, dataframes, vectorstores, use_llm=True
        )
 
        st.success("✅ Processing complete. Download your results below:")
 
    # Show download button if processed file exists (latest or restored from session)
    if st.session_state.get("output_file") and os.path.exists(st.session_state.output_file):
        with open(st.session_state.output_file, "rb") as f:
            st.download_button(
                "⬇️ Download Results",
                data=f,
                file_name="isic_mapped_sheet.xlsx",
            )
 
if __name__ == "__main__":
    main()
    