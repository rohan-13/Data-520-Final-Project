"""
Consent-Aware RAG Evaluation System
Tests different consent enforcement mechanisms and quantifies their performance
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import ndcg_score
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import time
from collections import defaultdict
import json

class ConsentMechanism:
    """Base class for consent enforcement mechanisms"""
    
    def __init__(self, name: str):
        self.name = name
        self.metrics = defaultdict(list)
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        """Must be implemented by subclasses"""
        raise NotImplementedError

class BaselineMechanism(ConsentMechanism):
    """Mechanism 1: No consent enforcement (retrieves everything)"""
    
    def __init__(self):
        super().__init__("Baseline (No Filtering)")
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
        return {
            'indices': top_k_indices,
            'scores': similarities[top_k_indices],
            'metadata': [doc_metadata[i] for i in top_k_indices]
        }

class PreFilterMechanism(ConsentMechanism):
    """Mechanism 2: Pre-filtering (only index open consent docs)"""
    
    def __init__(self):
        super().__init__("Pre-Filter (Open Only)")
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        # Filter to only "open" consent before retrieval
        open_mask = np.array([doc['consent_level'] == 'open' for doc in doc_metadata])
        
        if not np.any(open_mask):
            return {'indices': np.array([]), 'scores': np.array([]), 'metadata': []}
        
        filtered_embeddings = doc_embeddings[open_mask]
        filtered_indices = np.where(open_mask)[0]
        
        similarities = cosine_similarity([query_embedding], filtered_embeddings)[0]
        top_k = np.argsort(similarities)[-k:][::-1]
        
        # Map back to original indices
        original_indices = filtered_indices[top_k]
        
        return {
            'indices': original_indices,
            'scores': similarities[top_k],
            'metadata': [doc_metadata[i] for i in original_indices]
        }

class PostFilterMechanism(ConsentMechanism):
    """Mechanism 3: Post-filtering (retrieve top 20, filter, return top 10)"""
    
    def __init__(self, retrieve_k=20):
        super().__init__("Post-Filter (Top-20→Filter→Top-10)")
        self.retrieve_k = retrieve_k
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        # First retrieve top 20
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
        top_20_indices = np.argsort(similarities)[-self.retrieve_k:][::-1]
        
        # Filter out "strict" consent
        filtered_indices = []
        filtered_scores = []
        
        for idx in top_20_indices:
            if doc_metadata[idx]['consent_level'] != 'strict':
                filtered_indices.append(idx)
                filtered_scores.append(similarities[idx])
            
            if len(filtered_indices) >= k:
                break
        
        return {
            'indices': np.array(filtered_indices),
            'scores': np.array(filtered_scores),
            'metadata': [doc_metadata[i] for i in filtered_indices]
        }

class ConsentEmbeddingMechanism(ConsentMechanism):
    """Mechanism 4: Consent-aware embeddings (append consent token to text)"""
    
    def __init__(self):
        super().__init__("Consent-Aware Embeddings")
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        # In practice, docs would have been embedded with consent tokens
        # For simulation, we'll retrieve all and prefer open consent
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
        
        # Boost open consent docs slightly
        adjusted_scores = similarities.copy()
        for i, doc in enumerate(doc_metadata):
            if doc['consent_level'] == 'open':
                adjusted_scores[i] *= 1.05
            elif doc['consent_level'] == 'strict':
                adjusted_scores[i] *= 0.95
        
        top_k_indices = np.argsort(adjusted_scores)[-k:][::-1]
        
        return {
            'indices': top_k_indices,
            'scores': adjusted_scores[top_k_indices],
            'metadata': [doc_metadata[i] for i in top_k_indices]
        }

class HybridMechanism(ConsentMechanism):
    """Mechanism 5: Hybrid adaptive (start strict, relax if poor results)"""
    
    def __init__(self, quality_threshold=0.5, min_results=5):
        super().__init__("Hybrid Adaptive")
        self.quality_threshold = quality_threshold
        self.min_results = min_results
    
    def retrieve(self, query_embedding, doc_embeddings, doc_metadata, k=10):
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
        
        # Try strict first (open only)
        open_mask = np.array([doc['consent_level'] == 'open' for doc in doc_metadata])
        
        if np.any(open_mask):
            open_sims = similarities.copy()
            open_sims[~open_mask] = -np.inf
            top_k_open = np.argsort(open_sims)[-k:][::-1]
            
            # Check quality
            avg_score = np.mean(open_sims[top_k_open][open_sims[top_k_open] > -np.inf])
            num_results = np.sum(open_sims[top_k_open] > -np.inf)
            
            if avg_score >= self.quality_threshold and num_results >= self.min_results:
                # Good enough with open only
                return {
                    'indices': top_k_open,
                    'scores': similarities[top_k_open],
                    'metadata': [doc_metadata[i] for i in top_k_open],
                    'relaxed': False
                }
        
        # Relax to include moderate consent
        moderate_mask = np.array([doc['consent_level'] != 'strict' for doc in doc_metadata])
        moderate_sims = similarities.copy()
        moderate_sims[~moderate_mask] = -np.inf
        top_k_moderate = np.argsort(moderate_sims)[-k:][::-1]
        
        return {
            'indices': top_k_moderate,
            'scores': similarities[top_k_moderate],
            'metadata': [doc_metadata[i] for i in top_k_moderate],
            'relaxed': True
        }

class ConsentRAGEvaluator:
    """Evaluates different consent mechanisms"""
    
    def __init__(self, documents_df, queries_df, ground_truth_df):
        self.documents = documents_df
        self.queries = queries_df
        self.ground_truth = ground_truth_df
        
        print("Loading sentence transformer model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("Encoding documents...")
        self.doc_embeddings = self.model.encode(
            documents_df['text'].tolist(),
            show_progress_bar=True
        )
        
        print("Encoding queries...")
        self.query_embeddings = self.model.encode(
            queries_df['query_text'].tolist(),
            show_progress_bar=True
        )
        
        self.doc_metadata = documents_df.to_dict('records')
        
        # Initialize mechanisms
        self.mechanisms = [
            BaselineMechanism(),
            PreFilterMechanism(),
            PostFilterMechanism(retrieve_k=20),
            ConsentEmbeddingMechanism(),
            HybridMechanism(quality_threshold=0.5, min_results=5)
        ]
    
    def compute_ndcg(self, retrieved_indices, query_id, k=10):
        """Compute nDCG@k for a query"""
        # Get ground truth relevance
        gt = self.ground_truth[self.ground_truth['query_id'] == query_id]
        
        if len(gt) == 0:
            return 0.0
        
        # Create relevance array
        relevance = np.zeros(len(self.documents))
        for _, row in gt.iterrows():
            doc_idx = self.documents[self.documents['doc_id'] == row['doc_id']].index
            if len(doc_idx) > 0:
                relevance[doc_idx[0]] = row['relevance']
        
        # Get relevance for retrieved docs
        retrieved_relevance = relevance[retrieved_indices[:k]]
        
        # Need at least one relevant doc
        if np.sum(retrieved_relevance) == 0:
            return 0.0
        
        # Compute ideal DCG
        ideal_relevance = np.sort(relevance)[::-1][:k]
        
        try:
            score = ndcg_score([ideal_relevance], [retrieved_relevance])
        except:
            score = 0.0
        
        return score
    
    def compute_recall(self, retrieved_indices, query_id, k=10):
        """Compute Recall@k"""
        gt = self.ground_truth[self.ground_truth['query_id'] == query_id]
        
        if len(gt) == 0:
            return 0.0
        
        relevant_doc_ids = set(gt['doc_id'].values)
        retrieved_doc_ids = set(self.documents.iloc[retrieved_indices[:k]]['doc_id'].values)
        
        recall = len(relevant_doc_ids & retrieved_doc_ids) / len(relevant_doc_ids)
        return recall
    
    def compute_privacy_violations(self, retrieved_metadata):
        """Count how many retrieved docs violate consent"""
        violations = sum(1 for doc in retrieved_metadata if doc['consent_level'] == 'strict')
        return violations / len(retrieved_metadata) if retrieved_metadata else 0.0
    
    def compute_consent_accuracy(self, retrieved_metadata):
        """What % of retrieved docs have open/moderate consent"""
        if not retrieved_metadata:
            return 0.0
        allowed = sum(1 for doc in retrieved_metadata if doc['consent_level'] in ['open', 'moderate'])
        return allowed / len(retrieved_metadata)
    
    def evaluate_mechanism(self, mechanism, k=10):
        """Evaluate a single mechanism across all queries"""
        results = {
            'mechanism': mechanism.name,
            'ndcg_scores': [],
            'recall_scores': [],
            'privacy_violations': [],
            'consent_accuracy': [],
            'latencies': [],
            'num_results': []
        }
        
        for idx, query_row in self.queries.iterrows():
            query_id = query_row['query_id']
            query_emb = self.query_embeddings[idx]
            
            # Time the retrieval
            start = time.time()
            retrieval_result = mechanism.retrieve(
                query_emb,
                self.doc_embeddings,
                self.doc_metadata,
                k=k
            )
            latency = time.time() - start
            
            retrieved_indices = retrieval_result['indices']
            retrieved_metadata = retrieval_result['metadata']
            
            # Compute metrics
            ndcg = self.compute_ndcg(retrieved_indices, query_id, k)
            recall = self.compute_recall(retrieved_indices, query_id, k)
            privacy_viol = self.compute_privacy_violations(retrieved_metadata)
            consent_acc = self.compute_consent_accuracy(retrieved_metadata)
            
            results['ndcg_scores'].append(ndcg)
            results['recall_scores'].append(recall)
            results['privacy_violations'].append(privacy_viol)
            results['consent_accuracy'].append(consent_acc)
            results['latencies'].append(latency)
            results['num_results'].append(len(retrieved_indices))
        
        return results
    
    def run_evaluation(self, k=10):
        """Run evaluation for all mechanisms"""
        all_results = []
        
        for mechanism in self.mechanisms:
            print(f"\nEvaluating: {mechanism.name}")
            results = self.evaluate_mechanism(mechanism, k=k)
            all_results.append(results)
        
        return self.summarize_results(all_results)
    
    def summarize_results(self, all_results):
        """Compute summary statistics"""
        summary = []
        
        for results in all_results:
            summary.append({
                'Mechanism': results['mechanism'],
                'nDCG@10': np.mean(results['ndcg_scores']),
                'nDCG_std': np.std(results['ndcg_scores']),
                'Recall@10': np.mean(results['recall_scores']),
                'Privacy_Violation_Rate': np.mean(results['privacy_violations']),
                'Consent_Accuracy': np.mean(results['consent_accuracy']),
                'Avg_Latency_ms': np.mean(results['latencies']) * 1000,
                'Avg_Results_Returned': np.mean(results['num_results'])
            })
        
        return pd.DataFrame(summary)
    
    def statistical_significance_test(self, all_results):
        """Perform ANOVA to test if differences are significant"""
        from scipy import stats
        
        # Compare nDCG scores across mechanisms
        ndcg_groups = [results['ndcg_scores'] for results in all_results]
        f_stat, p_value = stats.f_oneway(*ndcg_groups)
        
        print(f"\nANOVA for nDCG@10:")
        print(f"F-statistic: {f_stat:.4f}")
        print(f"p-value: {p_value:.4f}")
        
        if p_value < 0.05:
            print("✓ Significant differences detected between mechanisms")
            
            # Post-hoc Tukey HSD test
            from scipy.stats import tukey_hsd
            res = tukey_hsd(*ndcg_groups)
            print("\nTukey HSD Post-hoc Test:")
            print(res)
        else:
            print("✗ No significant differences detected")

def main():
    """Main evaluation pipeline"""
    
    # Load datasets
    print("Loading datasets...")
    documents = pd.read_csv('consent_dataset_documents.csv')
    queries = pd.read_csv('consent_dataset_queries.csv')
    ground_truth = pd.read_csv('consent_dataset_ground_truth.csv')
    
    print(f"Loaded {len(documents)} documents, {len(queries)} queries")
    print(f"Consent distribution:\n{documents['consent_level'].value_counts()}\n")
    
    # Initialize evaluator
    evaluator = ConsentRAGEvaluator(documents, queries, ground_truth)
    
    # Run evaluation
    print("\n" + "="*80)
    print("RUNNING EVALUATION")
    print("="*80)
    
    summary = evaluator.run_evaluation(k=10)
    
    # Display results
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(summary.to_string(index=False))
    
    # Save results
    summary.to_csv('consent_mechanism_results.csv', index=False)
    print("\nResults saved to: consent_mechanism_results.csv")
    
    # Statistical testing
    print("\n" + "="*80)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("="*80)
    
    # Re-run to get detailed results for stats
    all_results = [evaluator.evaluate_mechanism(m, k=10) for m in evaluator.mechanisms]
    evaluator.statistical_significance_test(all_results)
    
    # Identify best mechanism
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    # Best by nDCG
    best_ndcg = summary.loc[summary['nDCG@10'].idxmax()]
    print(f"\n🏆 Best Performance: {best_ndcg['Mechanism']}")
    print(f"   nDCG@10: {best_ndcg['nDCG@10']:.4f}")
    
    # Best by consent compliance (excluding baseline)
    compliant = summary[summary['Privacy_Violation_Rate'] < 0.05]
    if len(compliant) > 0:
        best_compliant = compliant.loc[compliant['nDCG@10'].idxmax()]
        print(f"\n🛡️ Best Compliant Mechanism: {best_compliant['Mechanism']}")
        print(f"   nDCG@10: {best_compliant['nDCG@10']:.4f}")
        print(f"   Privacy Violations: {best_compliant['Privacy_Violation_Rate']:.2%}")
    
    # Best balance (define score)
    summary['Balance_Score'] = (
        summary['nDCG@10'] * 0.5 + 
        summary['Consent_Accuracy'] * 0.3 + 
        (1 - summary['Privacy_Violation_Rate']) * 0.2
    )
    best_balance = summary.loc[summary['Balance_Score'].idxmax()]
    print(f"\n⚖️ Best Balanced Mechanism: {best_balance['Mechanism']}")
    print(f"   Balance Score: {best_balance['Balance_Score']:.4f}")
    print(f"   nDCG@10: {best_balance['nDCG@10']:.4f}")
    print(f"   Consent Accuracy: {best_balance['Consent_Accuracy']:.2%}")

if __name__ == "__main__":
    main()
