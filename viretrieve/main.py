#!/usr/bin/env python3
"""
ViRetrieve - Vietnamese Information Retrieval System
Main entry point for CLI usage.
"""

import argparse
import time
import sys

from src.preprocessing.dataset import DatasetLoader, get_sample_queries
from src.preprocessing.preprocessor import Preprocessor
from src.retrieval import (
    BooleanRetrieval, TfidfRetrieval, BM25Retrieval,
    LanguageModelRetrieval, DFRRetrieval, PL2Retrieval,
    EnsembleRetrieval
)
from src.reranking import ProximityReranker
from src.explainability import Explainer
from src.evaluation import Evaluator


def build_retrievers(documents, tokenized_docs):
    """Build all retrieval indexes."""
    doc_dicts = [doc.to_dict() for doc in documents]

    retrievers = {
        'Boolean': BooleanRetrieval(),
        'TF-IDF': TfidfRetrieval(),
        'BM25': BM25Retrieval(k1=1.5, b=0.75),
        'LM': LanguageModelRetrieval(lambda_=0.6),
        'DFR': DFRRetrieval(method='standard'),
        'PL2': PL2Retrieval(c=1.0),
    }

    for name, retriever in retrievers.items():
        retriever.index(doc_dicts, tokenized_docs)
        print(f"  ✓ Indexed {name}")

    return retrievers


def run_search_query(query, retrievers, preprocessor, method='BM25', top_k=10):
    """Run a search query and return results with explanation."""
    tokenized = preprocessor.preprocess(query)
    print(f"\nQuery: {query}")
    print(f"Tokens: {tokenized}")

    retriever = retrievers.get(method)
    if not retriever:
        print(f"Unknown method: {method}")
        return

    start = time.time()
    results = retriever.search(query, tokenized, top_k=top_k)
    elapsed = time.time() - start

    print(f"\n{method} Results ({elapsed*1000:.2f}ms):")
    print("-" * 60)

    explainer = Explainer()
    breakdowns = explainer.explain_results(results, query, tokenized)

    for i, bd in enumerate(breakdowns):
        print(f"\n{i+1}. {bd.title[:60]}...")
        print(f"   Score: {bd.final_score:.4f}")
        print(f"   Matched: {len(bd.matched_terms)}/{len(tokenized)} terms")
        print(f"   {bd.human_explanation}")

    return results


def run_evaluation(retrievers, queries, qrels, preprocessor, evaluator):
    """Run evaluation on all retrieval methods."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for method_name, retriever in retrievers.items():
        retrieved_results = {}

        for i, query in enumerate(queries):
            qid = f"q{i+1:03d}"
            tokenized = preprocessor.preprocess(query)
            results = retriever.search(query, tokenized, top_k=10)
            retrieved_results[qid] = [r.doc_id for r in results]

        metrics = evaluator.evaluate(retrieved_results, qrels)
        print(f"\n{method_name}:")
        print(f"  MAP@10:  {metrics['map']:.4f}")
        print(f"  MRR@10:  {metrics['mrr']:.4f}")
        print(f"  NDCG@10: {metrics['ndcg']:.4f}")


def generate_qrels(documents, queries, preprocessor, tokenized_docs):
    """Generate synthetic qrels for evaluation."""
    qrels = {}
    for i, query in enumerate(queries):
        qid = f"q{i+1:03d}"
        query_tokens = preprocessor.preprocess(query)

        relevant = set()
        for doc_idx, tokens in enumerate(tokenized_docs):
            matches = sum(1 for t in query_tokens if t in tokens)
            if matches >= len(query_tokens) * 0.5 and matches > 0:
                relevant.add(documents[doc_idx].id)

        qrels[qid] = relevant

    return {k: v for k, v in qrels.items() if len(v) >= 5}


def main():
    parser = argparse.ArgumentParser(description='ViRetrieve - Vietnamese IR System')
    parser.add_argument('--mode', choices=['search', 'eval', 'demo'], default='demo',
                        help='Mode: search (CLI), eval (benchmark), demo (interactive)')
    parser.add_argument('--query', type=str, help='Search query')
    parser.add_argument('--method', type=str, default='BM25',
                        choices=['Boolean', 'TF-IDF', 'BM25', 'LM', 'DFR', 'PL2'],
                        help='Retrieval method')
    parser.add_argument('--top-k', type=int, default=10, help='Number of results')
    parser.add_argument('--n-docs', type=int, default=5000, help='Number of documents to generate')
    parser.add_argument('--n-queries', type=int, default=20, help='Number of queries for evaluation')

    args = parser.parse_args()

    print("ViRetrieve - Vietnamese Information Retrieval System")
    print("=" * 60)

    # Load and preprocess data
    print("\nLoading dataset...")
    loader = DatasetLoader()
    documents = loader.load(use_scraper=True, target_docs=args.n_docs)
    print(f"  Loaded {len(documents)} documents")

    print("\nPreprocessing...")
    preprocessor = Preprocessor()
    tokenized_docs = [preprocessor.preprocess(doc.get_text()) for doc in documents]
    print(f"  Preprocessed {len(tokenized_docs)} documents")

    # Build indexes
    print("\nBuilding indexes...")
    retrievers = build_retrievers(documents, tokenized_docs)

    if args.mode == 'search':
        if not args.query:
            print("Error: --query required for search mode")
            return 1

        run_search_query(args.query, retrievers, preprocessor, args.method, args.top_k)

    elif args.mode == 'eval':
        queries = get_sample_queries(args.n_queries)
        qrels = generate_qrels(documents, queries, preprocessor, tokenized_docs)
        print(f"\nGenerated qrels for {len(qrels)} queries")

        evaluator = Evaluator(k=10)
        run_evaluation(retrievers, queries, qrels, preprocessor, evaluator)

    else:  # demo mode
        print("\n" + "=" * 60)
        print("DEMO MODE - Interactive Search")
        print("=" * 60)
        print("\nAvailable methods:", ", ".join(retrievers.keys()))
        print("Type 'quit' to exit\n")

        while True:
            try:
                query = input("Search> ")
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query.strip():
                    continue

                print()
                for method in ['BM25', 'TF-IDF', 'Boolean']:
                    run_search_query(query, retrievers, preprocessor, method, args.top_k)
                    print()

            except (KeyboardInterrupt, EOFError):
                break

    print("\nDone.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
