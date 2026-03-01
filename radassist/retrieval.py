"""
ClinicalBERT + K-Means Patient Retrieval
==========================================

MCP-style TOOL: given a clinical query, find the K most similar
patients from a historical cohort using medical NLP embeddings.

Architecture:
    1. Embed query text using a medical sentence transformer
    2. Compare against pre-computed cohort embeddings
    3. Return top-K matches with similarity scores and outcomes

Fallback: TF-IDF + cosine similarity if sentence-transformers unavailable.
"""

from __future__ import annotations

import logging
import hashlib
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Synthetic cohort for demo (50 patients with known outcomes)
# ---------------------------------------------------------------------------

SYNTHETIC_COHORT = [
    {"patient_id": f"REF-{i:03d}", "recist_history": outcome, "summary": desc}
    for i, (outcome, desc) in enumerate([
        ("SD→SD→SD", "Stable small cell lung nodule, 18mm, no change over 12 months"),
        ("SD→PR→PR", "Adenocarcinoma responding to immunotherapy, F1 25→18→12mm"),
        ("SD→PD→PD", "Rapid growth of right upper lobe mass, new hepatic metastases"),
        ("PR→PR→SD", "Initial good response to chemo, now plateaued at 15mm"),
        ("PD→PD→PD", "Uncontrolled progression, pleural effusion, new brain mets"),
        ("SD→SD→PD", "Long stable phase followed by sudden breakout progression"),
        ("CR→CR→CR", "Complete resolution of all measurable lesions after SBRT"),
        ("PR→SD→SD", "Partial response then durable stability, 22mm→14mm→15mm"),
        ("PD→PR→SD", "Switched therapy line, initial improvement then stabilization"),
        ("SD→PD→PD", "Slow growth with new lymph node involvement, F1 20→24→30mm"),
        ("PR→PR→CR", "Excellent response to targeted therapy, near complete resolution"),
        ("SD→SD→PR", "Delayed response, improvement only seen after 6 months"),
        ("PD→PD→SD", "Aggressive initially, stabilized on second-line treatment"),
        ("PR→SD→PD", "Initial response lost, resistance developed at month 9"),
        ("SD→PR→PR", "Gradual improvement with combination immunotherapy"),
        ("CR→SD→SD", "Post-surgery surveillance, no recurrence at 18 months"),
        ("PD→SD→PR", "New regimen controlling previously progressive disease"),
        ("SD→SD→SD", "Indolent ground-glass opacity, watchful waiting appropriate"),
        ("PR→PR→PR", "Continuous shrinking on TKI therapy, F1 40→28→18→12mm"),
        ("PD→PD→PD", "Refractory disease, multiple new sites, poor prognosis"),
        ("SD→PD→PR", "Brief progression corrected by adding bevacizumab"),
        ("PR→CR→CR", "Near-complete response followed by sustained remission"),
        ("SD→SD→PD", "Stable 2 years then progression with new bone metastases"),
        ("PD→PR→PR", "Dramatic response to checkpoint inhibitor after chemo failure"),
        ("PR→SD→SD", "Good initial response, long-term stability at low tumor burden"),
        ("SD→PR→SD", "Fluctuating response, overall tumor control maintained"),
        ("PD→SD→SD", "Aggressive onset contained by multi-agent chemotherapy"),
        ("CR→CR→SD", "Complete response maintained, tiny residual scar tissue"),
        ("PR→PD→PD", "Loss of response with emergence of resistant clone"),
        ("SD→SD→CR", "Very slow complete response over 24 months of immunotherapy"),
        ("PD→PR→CR", "Exceptional responder to experimental combination therapy"),
        ("SD→PD→SD", "Temporary progression resolved as pseudoprogression on IO"),
        ("PR→PR→PD", "Good response for 12 months then acquired resistance"),
        ("PD→PD→PR", "Third-line therapy showing promise, partial regression"),
        ("SD→PR→CR", "Gradual complete response to maintenance pemetrexed"),
        ("CR→SD→PD", "Complete response lost at 3 years, late recurrence"),
        ("PR→SD→PR", "Alternating plateau and improvement phases"),
        ("PD→SD→PD", "Brief stabilization insufficient, continued progression"),
        ("SD→SD→PR", "Very gradual response only visible on volumetric analysis"),
        ("PR→CR→SD", "Near-complete response with minimal residual disease"),
        ("PD→PR→SD", "Second-line brought partial control, now monitoring"),
        ("SD→PD→PD", "Sudden acceleration after stable phase, liver mets appeared"),
        ("PR→PR→SD", "Robust initial response settling into stable state"),
        ("CR→CR→CR", "Complete remission maintained at 2 years, off treatment"),
        ("SD→SD→PD", "Indolent progression, might benefit from active surveillance"),
        ("PD→PD→PR", "Late response to immunotherapy after initial pseudo-progression"),
        ("PR→SD→CR", "Gradual path to complete response over 18 months"),
        ("SD→PR→PD", "Transient response followed by breakthrough progression"),
        ("PD→PR→PR", "Sustained response to novel ADC therapy"),
        ("SD→SD→SD", "Calcified granuloma, benign, no treatment needed"),
    ])
]


class ClinicalRetriever:
    """
    MCP-style tool: Query Text → Top-K Similar Patients.

    Uses ClinicalBERT/PubMedBERT embeddings + cosine similarity.
    Falls back to TF-IDF if sentence-transformers unavailable.
    """

    def __init__(self, model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO"):
        self._model = None
        self._cohort_embeddings: Optional[np.ndarray] = None
        self._backend = "none"
        self._model_name = model_name

        self._init_embedder(model_name)
        if self._model is not None:
            self._precompute_cohort()

    def _init_embedder(self, model_name: str):
        """Try to load sentence-transformers, fall back to TF-IDF."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading medical embedder: {model_name}...")
            self._model = SentenceTransformer(model_name)
            self._backend = "sentence_transformers"
            logger.info("ClinicalBERT embedder ready.")
        except ImportError:
            logger.warning("sentence-transformers not installed. Using TF-IDF fallback.")
            self._init_tfidf_fallback()
        except Exception as e:
            logger.warning(f"Failed to load {model_name}: {e}. Using TF-IDF fallback.")
            self._init_tfidf_fallback()

    def _init_tfidf_fallback(self):
        """Initialize TF-IDF vectorizer as lightweight fallback."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(max_features=500, stop_words="english")
            summaries = [p["summary"] for p in SYNTHETIC_COHORT]
            self._cohort_tfidf = self._tfidf.fit_transform(summaries)
            self._backend = "tfidf"
            logger.info("TF-IDF fallback ready.")
        except ImportError:
            logger.warning("sklearn not available. Retrieval disabled.")
            self._backend = "none"

    def _precompute_cohort(self):
        """Pre-compute embeddings for the entire cohort."""
        summaries = [
            f"{p['recist_history']} - {p['summary']}" for p in SYNTHETIC_COHORT
        ]
        self._cohort_embeddings = self._model.encode(
            summaries, show_progress_bar=False, normalize_embeddings=True
        )
        logger.info(f"Pre-computed embeddings for {len(SYNTHETIC_COHORT)} cohort patients.")

    @property
    def is_ready(self) -> bool:
        return self._backend != "none"

    def find_similar(
        self,
        query_text: str,
        k: int = 3,
        min_similarity: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Find the K most similar patients in the cohort.

        Args:
            query_text: Clinical description of the current patient
            k: Number of similar patients to return
            min_similarity: Minimum cosine similarity threshold

        Returns:
            List of dicts with: patient_id, recist_history, summary, similarity_score
        """
        if self._backend == "sentence_transformers":
            return self._search_embeddings(query_text, k, min_similarity)
        elif self._backend == "tfidf":
            return self._search_tfidf(query_text, k, min_similarity)
        else:
            logger.warning("No retrieval backend available.")
            return []

    def _search_embeddings(self, query: str, k: int, min_sim: float) -> List[Dict]:
        """Search using sentence-transformer embeddings."""
        query_emb = self._model.encode(
            [query], normalize_embeddings=True
        )
        similarities = (query_emb @ self._cohort_embeddings.T).flatten()

        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim < min_sim:
                continue
            patient = SYNTHETIC_COHORT[idx]
            results.append({
                "patient_id": patient["patient_id"],
                "recist_history": patient["recist_history"],
                "summary": patient["summary"],
                "similarity_score": round(sim, 4),
                "retrieval_method": "ClinicalBERT",
            })

        return results

    def _search_tfidf(self, query: str, k: int, min_sim: float) -> List[Dict]:
        """Search using TF-IDF cosine similarity."""
        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = self._tfidf.transform([query])
        similarities = cosine_similarity(query_vec, self._cohort_tfidf).flatten()

        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim < min_sim:
                continue
            patient = SYNTHETIC_COHORT[idx]
            results.append({
                "patient_id": patient["patient_id"],
                "recist_history": patient["recist_history"],
                "summary": patient["summary"],
                "similarity_score": round(sim, 4),
                "retrieval_method": "TF-IDF",
            })

        return results


# ---------------------------------------------------------------------------
# Convenience function (used by graph.py as a tool)
# ---------------------------------------------------------------------------

_retriever_instance: Optional[ClinicalRetriever] = None


def find_similar_patients(query_text: str, k: int = 3) -> List[Dict[str, Any]]:
    """Singleton wrapper for easy tool-style calling."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = ClinicalRetriever()
    return _retriever_instance.find_similar(query_text, k=k)
