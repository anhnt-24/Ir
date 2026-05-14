"""
ViRetrieve Streamlit Demo App

Usage:
    streamlit run app/streamlit_demo.py
"""

import streamlit as st
import time
from typing import List, Dict

from src.preprocessing.preprocessor import Preprocessor
from src.preprocessing.dataset import DatasetLoader, Document
from src.retrieval import (
    BooleanRetrieval, TfidfRetrieval, BM25Retrieval,
    LanguageModelRetrieval, DFRRetrieval, PL2Retrieval,
    EnsembleRetrieval
)
from src.reranking import ProximityReranker, SaturationReranker, CombinedReranker
from src.explainability import Explainer


# Initialize session state
def init_session_state():
    if 'indexed' not in st.session_state:
        st.session_state.indexed = False
        st.session_state.documents = []
        st.session_state.tokenized_docs = []
        st.session_state.retrievers = {}
        st.session_state.preprocessor = Preprocessor()


@st.cache_resource
def load_and_index_data():
    """Load dataset and build all retrieval indexes."""
    # Load dataset with auto-download/scraping (synthetic for demo if needed)
    loader = DatasetLoader()
    # Try real data first, fall back to 5000 synthetic docs for demo
    documents = loader.load(use_scraper=True, target_docs=5000)

    # Preprocess all documents
    preprocessor = Preprocessor()
    tokenized_docs = [preprocessor.preprocess(doc.get_text()) for doc in documents]

    # Build retrievers
    retrievers = {
        'Boolean': BooleanRetrieval(),
        'TF-IDF': TfidfRetrieval(),
        'BM25': BM25Retrieval(),
        'LM (Jelinek-Mercer)': LanguageModelRetrieval(lambda_=0.6),
        'DFR': DFRRetrieval(),
        'PL2': PL2Retrieval(),
    }

    doc_dicts = [doc.to_dict() for doc in documents]

    # Index all methods
    for name, retriever in retrievers.items():
        retriever.index(doc_dicts, tokenized_docs)

    # Build ensemble
    ensemble = EnsembleRetrieval(
        methods=list(retrievers.values()),
        k=60
    )
    ensemble.index(doc_dicts, tokenized_docs)
    retrievers['Ensemble (RRF)'] = ensemble

    return documents, retrievers, preprocessor


def search_with_method(
    method,
    query: str,
    preprocessor: Preprocessor,
    top_k: int = 10
):
    """Search using a specific method."""
    tokenized = preprocessor.preprocess(query)
    start = time.time()
    results = method.search(query, tokenized, top_k=top_k)
    elapsed = time.time() - start
    return results, elapsed, tokenized


def display_results(results: List, query: str, tokenized_query: List[str], show_explanation: bool = True):
    """Display search results with explainability."""
    if not results:
        st.info("Không tìm thấy kết quả phù hợp.")
        return

    explainer = Explainer()
    breakdowns = explainer.explain_results(results, query, tokenized_query)

    for i, breakdown in enumerate(breakdowns):
        with st.container():
            col1, col2 = st.columns([4, 1])

            with col1:
                st.markdown(f"**{i+1}. {breakdown.title}**")
                st.caption(f"ID: {breakdown.doc_id}")

            with col2:
                st.metric("Điểm", f"{breakdown.final_score:.4f}")

            # Match info
            match_ratio = f"{len(breakdown.matched_terms)}/{len(tokenized_query)} từ khóa"
            st.markdown(f"Từ khóa: {'✓ ' + ', '.join(breakdown.matched_terms) if breakdown.matched_terms else '✗ Không khớp'} ({match_ratio})")

            # Method breakdown
            if breakdown.method_scores:
                methods_str = ", ".join([f"{k}: {v:.2f}" for k, v in breakdown.method_scores.items()])
                st.caption(f"Phương pháp: {methods_str}")

            # Proximity bonus
            if breakdown.proximity_bonus > 0:
                st.markdown(f":bulb: **Điểm cộng thêm (Proximity):** +{breakdown.proximity_bonus:.2f}")

            # Explanation
            if show_explanation:
                with st.expander("📖 Xem giải thích chi tiết"):
                    st.markdown(breakdown.human_explanation)

                    # Term details
                    st.markdown("**Chi tiết từ khóa:**")
                    for term, details in breakdown.term_details.items():
                        status = "✓" if details['matched'] else "✗"
                        st.markdown(f"  {status} `{term}`: {details['score']:.4f} (từ {details['method']})")

            st.divider()


def main():
    st.set_page_config(
        page_title="ViRetrieve Demo",
        page_icon="🔍",
        layout="wide"
    )

    init_session_state()

    st.title("🔍 ViRetrieve - Hệ thống Truy xuất Thông tin Tiếng Việt")
    st.markdown("""
    **ViRetrieve** là hệ thống tìm kiếm thông tin tiếng Việt sử dụng các phương pháp lexical (không dùng Neural Network).
    Hỗ trợ 6 phương pháp: Boolean, TF-IDF, BM25, Language Model, DFR, và PL2.
    """)

    # Sidebar - Method selection
    st.sidebar.header("Cài đặt")

    selected_methods = st.sidebar.multiselect(
        "Chọn phương pháp tìm kiếm",
        options=['Boolean', 'TF-IDF', 'BM25', 'LM (Jelinek-Mercer)', 'DFR', 'PL2', 'Ensemble (RRF)'],
        default=['BM25', 'TF-IDF']
    )

    top_k = st.sidebar.slider("Số kết quả", min_value=5, max_value=50, value=10)

    show_explanation = st.sidebar.checkbox("Hiển thị giải thích chi tiết", value=True)

    # Load data
    with st.spinner("Đang tải dữ liệu và xây dựng chỉ mục..."):
        try:
            documents, retrievers, preprocessor = load_and_index_data()
            st.sidebar.success(f"Đã tải {len(documents)} tài liệu")
        except Exception as e:
            st.error(f"Lỗi khi tải dữ liệu: {e}")
            return

    # Search box
    query = st.text_input(
        "Nhập truy vấn tìm kiếm:",
        placeholder="Ví dụ: trí tuệ nhân tạo, giá vàng hôm nay, iPhone mới...",
        label_visibility="collapsed"
    )

    if query:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**Kết quả tìm kiếm cho:** `{query}`")

        # Run search for selected methods
        if not selected_methods:
            st.warning("Vui lòng chọn ít nhất một phương pháp tìm kiếm.")
            return

        for method_name in selected_methods:
            if method_name not in retrievers:
                continue

            method = retrievers[method_name]

            with st.expander(f"📊 {method_name}", expanded=(method_name == selected_methods[0])):
                results, elapsed, tokenized = search_with_method(
                    method, query, preprocessor, top_k
                )

                st.caption(f"Thời gian tìm kiếm: {elapsed*1000:.2f} ms | Từ khóa: {' '.join(tokenized)}")

                display_results(results[:top_k], query, tokenized, show_explanation)


if __name__ == "__main__":
    main()
