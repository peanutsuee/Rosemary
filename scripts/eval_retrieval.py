#!/usr/bin/env python3
"""Standalone offline retrieval evaluator for Rosemary (BM25-only or real Embedding mode).

Reports:
- Positive query hit rate (top-K and top-1)
- Negative / chitchat 0-recall false-positive rate
- Vector cosine similarity percentiles (p10/p25/p50/p75/p90/p95/min/max) for calibrating
  `ROSEMARY_MIN_VECTOR_SIMILARITY` across different Embedding models.

Usage examples:
  # 1. Self-contained local BM25 smoke eval using examples/eval_queries.example.json
  python scripts/eval_retrieval.py

  # 2. Eval against a real Rosemary DB in BM25 mode
  python scripts/eval_retrieval.py --db-path data/rosemary.db --queries my_eval.json

  # 3. Real OpenAI-compatible Embedding mode (reads ROSEMARY_EMBED_* env vars by default)
  python scripts/eval_retrieval.py --mode embed --min-vector-similarity 0.45

  # 4. Sweep multiple thresholds & output JSON
  python scripts/eval_retrieval.py --mode embed --thresholds 0.35,0.45,0.55,0.65 --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Allow standalone execution without editable install
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rosemary.config import RosemaryConfig
from rosemary.providers import (
    EmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from rosemary.retrieval import DEFAULT_MIN_VECTOR_SIMILARITY, recall_parts
from rosemary.service import RosemaryService
from rosemary.tokenizer import ChineseTokenizer


class _CharTrigramMockEmbedProvider:
    """Deterministic offline hash-projection embedding provider for `--mode mock-embed`."""

    def __init__(self, model_name: str = "mock-char-trigram-v1", dim: int = 128) -> None:
        self.model_name = model_name
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            cleaned = "".join(ch.lower() for ch in text if ch.strip())
            grams: list[str] = []
            if len(cleaned) >= 2:
                grams.extend(cleaned[i : i + 2] for i in range(len(cleaned) - 1))
            if len(cleaned) >= 3:
                grams.extend(cleaned[i : i + 3] for i in range(len(cleaned) - 2))
            if not grams and cleaned:
                grams.append(cleaned)
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


def compute_percentiles(values: Sequence[float]) -> dict[str, float] | None:
    """Compute min/p10/p25/p50/p75/p90/p95/max using linear interpolation."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def _pct(p: float) -> float:
        if n == 1:
            return ordered[0]
        pos = (p / 100.0) * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return ordered[lo]
        frac = pos - lo
        return ordered[lo] + (ordered[hi] - ordered[lo]) * frac

    return {
        "count": float(n),
        "min": round(ordered[0], 4),
        "p10": round(_pct(10), 4),
        "p25": round(_pct(25), 4),
        "p50": round(_pct(50), 4),
        "p75": round(_pct(75), 4),
        "p90": round(_pct(90), 4),
        "p95": round(_pct(95), 4),
        "max": round(ordered[-1], 4),
    }


def _seed_synthetic_service(
    dataset: dict[str, Any],
    *,
    db_path: Path,
    embed_provider: EmbeddingProvider | None,
) -> RosemaryService:
    cfg = RosemaryConfig(db_path=db_path, backup_monitor_enabled=False)
    service = RosemaryService(
        cfg,
        tokenizer=ChineseTokenizer(isolated=True),
        embed_provider=embed_provider,
    )

    for boot_item in dataset.get("boot_docs") or []:
        slug = str(boot_item.get("slug") or "boot:profile")
        content = str(boot_item.get("content") or "").strip()
        sens = str(boot_item.get("sensitivity") or "light")
        if content:
            service.ink(
                "boot",
                [{"content": content, "sensitivity": sens}],
                target_id=slug,
                enqueue_summary=False,
                enqueue_derive=False,
                allow_duplicate=True,
            )

    for idx, doc_item in enumerate(dataset.get("corpus") or []):
        doc_type = str(doc_item.get("doc_type") or "diary")
        content = str(doc_item.get("content") or "").strip()
        if not content:
            continue
        sens = str(doc_item.get("sensitivity") or "light")
        occurred_start = doc_item.get("occurred_start") or f"2026-11-{(idx % 28) + 1:02d}T12:00:00+08:00"
        target_id = doc_item.get("target_id")
        service.ink(
            doc_type,
            [{"content": content, "sensitivity": sens}],
            target_id=target_id,
            occurred_start=occurred_start,
            enqueue_summary=False,
            enqueue_derive=False,
            allow_duplicate=True,
        )

    # Backfill embeddings for all seeded non-boot parts when running with an embedding provider.
    if embed_provider is not None and getattr(embed_provider, "model_name", "").strip():
        model_name = embed_provider.model_name.strip()
        with service.db.read_conn() as conn:
            part_rows = conn.execute(
                """
                SELECT p.id, p.content
                FROM parts p
                JOIN documents d ON d.id = p.doc_id
                WHERE p.deleted_at IS NULL
                  AND d.deleted_at IS NULL
                  AND d.doc_type != 'boot'
                ORDER BY p.id ASC
                """
            ).fetchall()
        if part_rows:
            texts = [str(r["content"]) for r in part_rows]
            vectors = embed_provider.embed_texts(texts)
            with service.db.write_tx() as conn:
                for row, vec in zip(part_rows, vectors):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO part_embeddings (part_id, model_name, dim, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        (row["id"], model_name, len(vec), pack_vector(vec)),
                    )

    return service


def _load_db_vectors(
    service: RosemaryService,
    *,
    model_name: str,
    include_dark: bool,
    exclude_boot: bool,
) -> list[tuple[str, tuple[float, ...]]]:
    clauses = ["pe.model_name = ?", "p.deleted_at IS NULL", "e.deleted_at IS NULL", "d.deleted_at IS NULL"]
    params: list[Any] = [model_name]
    if not include_dark:
        clauses.append("p.sensitivity = 'light'")
        clauses.append("(d.fixed_sensitivity IS NULL OR d.fixed_sensitivity = 'light')")
    if exclude_boot:
        clauses.append("d.doc_type != 'boot'")
    where_sql = " AND ".join(clauses)
    with service.db.read_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT pe.part_id, pe.dim, pe.vector
            FROM part_embeddings pe
            JOIN parts p ON p.id = pe.part_id
            JOIN entries e ON e.id = p.entry_id
            JOIN documents d ON d.id = p.doc_id
            WHERE {where_sql}
            """,
            params,
        ).fetchall()
    out: list[tuple[str, tuple[float, ...]]] = []
    for row in rows:
        try:
            out.append((str(row["part_id"]), unpack_vector(row["vector"], expected_dim=int(row["dim"]))))
        except ValueError:
            continue
    return out


def _hit_matches_expected(hit_content: str, expected_keywords: Sequence[str]) -> bool:
    if not expected_keywords:
        return True
    lowered = hit_content.casefold()
    return any(str(kw).casefold() in lowered for kw in expected_keywords if str(kw).strip())


def evaluate_dataset(
    service: RosemaryService,
    queries: Sequence[dict[str, Any]],
    *,
    embed_provider: EmbeddingProvider | None = None,
    min_vector_similarity: float = DEFAULT_MIN_VECTOR_SIMILARITY,
    limit: int = 3,
    include_dark: bool = False,
    exclude_boot: bool = True,
) -> dict[str, Any]:
    """Run offline evaluation over `queries` and return structured metrics + per-query details."""
    exclude_doc_types = ("boot",) if exclude_boot else None
    active_model = (
        embed_provider.model_name.strip()
        if embed_provider is not None and getattr(embed_provider, "model_name", "").strip()
        else None
    )

    db_vectors: list[tuple[str, tuple[float, ...]]] = []
    if active_model is not None:
        db_vectors = _load_db_vectors(
            service,
            model_name=active_model,
            include_dark=include_dark,
            exclude_boot=exclude_boot,
        )

    positive_total = 0
    positive_hits = 0
    positive_top1_hits = 0
    negative_total = 0
    negative_fps = 0

    pos_top1_sims: list[float] = []
    neg_top1_sims: list[float] = []
    returned_vec_sims: list[float] = []
    details: list[dict[str, Any]] = []

    for idx, item in enumerate(queries, start=1):
        qid = str(item.get("id") or f"q{idx:02d}")
        q_text = str(item.get("query") or "").strip()
        if not q_text:
            continue
        expect_zero = bool(item.get("expect_zero_recall", False))
        expected_kws = [str(k) for k in (item.get("expected_keywords") or []) if str(k).strip()]
        q_include_dark = bool(item.get("include_dark", include_dark))
        category = str(item.get("category") or ("negative" if expect_zero else "positive"))

        # Compute raw max cosine similarity across DB vectors (for threshold calibration percentiles)
        raw_top1_sim: float | None = None
        if embed_provider is not None and db_vectors:
            q_vecs = embed_provider.embed_texts([q_text])
            if q_vecs and q_vecs[0]:
                q_vec = q_vecs[0]
                q_dim = len(q_vec)
                best_sim = -1.0
                for _, p_vec in db_vectors:
                    if len(p_vec) == q_dim:
                        s = cosine_similarity(q_vec, p_vec)
                        if s > best_sim:
                            best_sim = s
                if best_sim > -1.0:
                    raw_top1_sim = best_sim

        res = recall_parts(
            service.db,
            service.tokenizer,
            query=q_text,
            mode="hybrid",
            include_dark=q_include_dark,
            context_window=0,
            limit=limit,
            exclude_doc_types=exclude_doc_types,
            min_vector_similarity=min_vector_similarity,
            embed_provider=embed_provider,
            user_tz=service.config.user_tz,
            day_cutoff=service.config.day_cutoff,
        )
        hits = res["results"]
        for h in hits:
            if h.get("vector_similarity") is not None:
                returned_vec_sims.append(float(h["vector_similarity"]))

        if expect_zero:
            negative_total += 1
            is_fp = len(hits) > 0
            if is_fp:
                negative_fps += 1
            if raw_top1_sim is not None:
                neg_top1_sims.append(raw_top1_sim)
            passed = not is_fp
        else:
            positive_total += 1
            matched_any = any(_hit_matches_expected(h["content"], expected_kws) for h in hits)
            matched_top1 = bool(hits) and _hit_matches_expected(hits[0]["content"], expected_kws)
            if matched_any:
                positive_hits += 1
            if matched_top1:
                positive_top1_hits += 1
            if raw_top1_sim is not None:
                pos_top1_sims.append(raw_top1_sim)
            passed = matched_any

        details.append(
            {
                "id": qid,
                "category": category,
                "query": q_text,
                "expect_zero_recall": expect_zero,
                "passed": passed,
                "result_count": len(hits),
                "raw_top1_similarity": round(raw_top1_sim, 4) if raw_top1_sim is not None else None,
                "top1_matched_via": hits[0]["matched_via"] if hits else [],
                "top1_vector_similarity": hits[0]["vector_similarity"] if hits else None,
                "top1_snippet": (hits[0]["content"][:60] + "…") if hits and len(hits[0]["content"]) > 60 else (hits[0]["content"] if hits else ""),
            }
        )

    hit_rate = (positive_hits / positive_total) if positive_total > 0 else 0.0
    top1_hit_rate = (positive_top1_hits / positive_total) if positive_total > 0 else 0.0
    fp_rate = (negative_fps / negative_total) if negative_total > 0 else 0.0

    return {
        "mode": "embed" if active_model is not None else "bm25",
        "embed_model": active_model,
        "min_vector_similarity": min_vector_similarity,
        "limit": limit,
        "summary": {
            "total_queries": positive_total + negative_total,
            "positive_total": positive_total,
            "positive_hits": positive_hits,
            "hit_rate": round(hit_rate, 4),
            "top1_hit_rate": round(top1_hit_rate, 4),
            "negative_total": negative_total,
            "negative_false_positives": negative_fps,
            "zero_recall_fp_rate": round(fp_rate, 4),
            "zero_recall_pass_rate": round(1.0 - fp_rate, 4),
        },
        "similarity_percentiles": {
            "positive_top1_raw": compute_percentiles(pos_top1_sims),
            "negative_top1_raw": compute_percentiles(neg_top1_sims),
            "returned_vector_hits": compute_percentiles(returned_vec_sims),
        }
        if active_model is not None
        else None,
        "details": details,
    }


def _build_provider_from_args(args: argparse.Namespace) -> EmbeddingProvider | None:
    if args.mode == "bm25":
        return None
    if args.mode == "mock-embed":
        return _CharTrigramMockEmbedProvider()
    cfg = RosemaryConfig.from_env(os.environ)
    base_url = (args.embed_base_url or cfg.embed_base_url or "").strip()
    api_key = (args.embed_api_key or cfg.embed_api_key or "").strip()
    model_name = (args.embed_model or cfg.embed_model or "").strip()
    if not base_url or not model_name:
        raise SystemExit(
            "Error: --mode embed requires --embed-base-url & --embed-model "
            "(or ROSEMARY_EMBED_BASE_URL & ROSEMARY_EMBED_MODEL env vars)."
        )
    return OpenAICompatibleEmbeddingProvider(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
    )


def _format_percentiles_line(label: str, pct: dict[str, float] | None) -> str:
    if not pct:
        return f"  {label}: (none)"
    return (
        f"  {label} (n={int(pct['count'])}): "
        f"min={pct['min']:.4f} p10={pct['p10']:.4f} p25={pct['p25']:.4f} "
        f"p50={pct['p50']:.4f} p75={pct['p75']:.4f} p90={pct['p90']:.4f} "
        f"p95={pct['p95']:.4f} max={pct['max']:.4f}"
    )


def _print_human_report(report: dict[str, Any], *, verbose: bool = False) -> None:
    s = report["summary"]
    print("=" * 72)
    print(
        f"Rosemary Offline Retrieval Eval | mode={report['mode']} "
        f"| model={report['embed_model'] or 'N/A'} "
        f"| min_vector_similarity={report['min_vector_similarity']} | limit={report['limit']}"
    )
    print("-" * 72)
    print(
        f"Positive Hit Rate (Top-{report['limit']}): "
        f"{s['positive_hits']}/{s['positive_total']} ({s['hit_rate'] * 100:.1f}%) "
        f"| Top-1: {s['top1_hit_rate'] * 100:.1f}%"
    )
    print(
        f"0-Recall False-Positive Rate: "
        f"{s['negative_false_positives']}/{s['negative_total']} ({s['zero_recall_fp_rate'] * 100:.1f}%) "
        f"| 0-Recall Pass: {s['zero_recall_pass_rate'] * 100:.1f}%"
    )
    sim_pct = report.get("similarity_percentiles")
    if sim_pct is None:
        print("Similarity Percentiles: N/A (BM25-only mode; pass --mode embed to calibrate thresholds)")
    else:
        print("Similarity Percentiles:")
        print(_format_percentiles_line("Positive Top-1 Raw", sim_pct["positive_top1_raw"]))
        print(_format_percentiles_line("Negative Top-1 Raw", sim_pct["negative_top1_raw"]))
        print(_format_percentiles_line("Returned Vector Hits", sim_pct["returned_vector_hits"]))

    failures = [d for d in report["details"] if not d["passed"]]
    if failures:
        print("-" * 72)
        print(f"Failed Queries ({len(failures)}):")
        for d in failures:
            kind = "FP (expected 0)" if d["expect_zero_recall"] else "MISS"
            print(
                f"  [{d['id']}] {kind} | sim={d['raw_top1_similarity']} "
                f"| hits={d['result_count']} | q={d['query']!r}"
            )
    if verbose:
        print("-" * 72)
        print("Per-Query Breakdown:")
        for d in report["details"]:
            status = "PASS" if d["passed"] else "FAIL"
            print(
                f"  [{d['id']}] {status} ({d['category']}) hits={d['result_count']} "
                f"raw_sim={d['raw_top1_similarity']} via={d['top1_matched_via']} q={d['query']!r}"
            )
    print("=" * 72)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Offline retrieval evaluator for Rosemary (BM25 / Embedding threshold calibration)."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=_REPO_ROOT / "examples" / "eval_queries.example.json",
        help="Path to eval queries JSON file (default: examples/eval_queries.example.json).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional existing Rosemary SQLite DB path. If omitted, seeds a temp DB from JSON corpus.",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "embed", "mock-embed"),
        default="bm25",
        help="Evaluation mode: local BM25, real OpenAI-compatible embed, or deterministic mock-embed.",
    )
    parser.add_argument("--embed-base-url", default="", help="Override ROSEMARY_EMBED_BASE_URL.")
    parser.add_argument("--embed-api-key", default="", help="Override ROSEMARY_EMBED_API_KEY.")
    parser.add_argument("--embed-model", default="", help="Override ROSEMARY_EMBED_MODEL.")
    parser.add_argument(
        "--min-vector-similarity",
        type=float,
        default=DEFAULT_MIN_VECTOR_SIMILARITY,
        help=f"Vector cosine similarity floor (default: {DEFAULT_MIN_VECTOR_SIMILARITY}).",
    )
    parser.add_argument(
        "--thresholds",
        default="",
        help="Optional comma-separated thresholds to sweep (e.g. 0.35,0.45,0.55,0.65).",
    )
    parser.add_argument("--limit", type=int, default=3, help="Max results returned per query (default: 3).")
    parser.add_argument("--include-dark", action="store_true", help="Include dark memories in evaluation.")
    parser.add_argument(
        "--include-boot",
        action="store_true",
        help="Include boot documents in recall results (excluded by default to match /recall-hook).",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-query breakdown.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    args = parser.parse_args(argv)

    dataset = json.loads(args.queries.read_text(encoding="utf-8"))
    queries = dataset.get("queries")
    if not isinstance(queries, list) or not queries:
        raise SystemExit(f"Error: {args.queries} has no non-empty 'queries' list.")

    embed_provider = _build_provider_from_args(args)

    thresholds: list[float]
    if args.thresholds.strip():
        thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    else:
        thresholds = [float(args.min_vector_similarity)]

    def _run_with_service(svc: RosemaryService) -> list[dict[str, Any]]:
        return [
            evaluate_dataset(
                svc,
                queries,
                embed_provider=embed_provider,
                min_vector_similarity=th,
                limit=args.limit,
                include_dark=args.include_dark,
                exclude_boot=not args.include_boot,
            )
            for th in thresholds
        ]

    if args.db_path is not None:
        if not args.db_path.exists():
            raise SystemExit(f"Error: DB path does not exist: {args.db_path}")
        cfg = RosemaryConfig(db_path=args.db_path, backup_monitor_enabled=False)
        svc = RosemaryService(cfg, tokenizer=ChineseTokenizer(isolated=True), embed_provider=embed_provider)
        reports = _run_with_service(svc)
    else:
        with tempfile.TemporaryDirectory(prefix="rosemary_eval_") as tmpdir:
            svc = _seed_synthetic_service(
                dataset,
                db_path=Path(tmpdir) / "eval.db",
                embed_provider=embed_provider,
            )
            reports = _run_with_service(svc)

    if args.as_json:
        payload: Any = reports[0] if len(reports) == 1 else {"reports": reports}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for report in reports:
            _print_human_report(report, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
