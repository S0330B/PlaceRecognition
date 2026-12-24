
import os
import re
import time
import torch
import pandas as pd

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_DIR = "features"
RESULT_DIR = "results"

# Published Gardens Point evaluation convention:
# A match within +/- 3 frames is considered correct.
GROUND_TRUTH_TOLERANCE = 3

TOP_K = 5

EXPERIMENTS = [
    ("day_left", "day_right"),
    ("night_right", "day_right"),
]


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(sequence):

    feature_path = os.path.join(
        FEATURE_DIR,
        f"{sequence}_features.pt"
    )

    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"Feature file not found: {feature_path}"
        )

    data = torch.load(
        feature_path,
        map_location="cpu",
        weights_only=True
    )

    features = data["features"].float()
    paths = data["paths"]

    return features.to(DEVICE), paths


# ============================================================
# EXTRACT FRAME NUMBER
# ============================================================

def get_frame_number(image_path):

    filename = Path(image_path).stem

    match = re.search(r"(\d+)$", filename)

    if match is None:
        raise ValueError(
            f"Cannot extract frame number from: {image_path}"
        )

    return int(match.group(1))


# ============================================================
# GROUND-TRUTH CHECK
# ============================================================

def is_correct_match(
    query_path,
    reference_path,
    tolerance=GROUND_TRUTH_TOLERANCE
):

    query_frame = get_frame_number(query_path)
    reference_frame = get_frame_number(reference_path)

    return (
        abs(query_frame - reference_frame) <= tolerance
    )


# ============================================================
# EVALUATE ONE EXPERIMENT
# ============================================================

def evaluate(
    query_sequence,
    reference_sequence,
    top_k=TOP_K
):

    print("\n" + "=" * 60)
    print(
        f"Evaluating: {query_sequence} -> {reference_sequence}"
    )
    print("=" * 60)

    query_features, query_paths = load_features(
        query_sequence
    )

    reference_features, reference_paths = load_features(
        reference_sequence
    )

    if query_features.shape[0] != len(query_paths):
        raise ValueError("Query feature/path count mismatch.")

    if reference_features.shape[0] != len(reference_paths):
        raise ValueError("Reference feature/path count mismatch.")

    if query_features.shape[1] != reference_features.shape[1]:
        raise ValueError("Feature dimensions do not match.")

    if not query_paths or not reference_paths:
        raise ValueError("Query or reference sequence is empty.")

    k = min(top_k, len(reference_paths))

    for _ in range(10):
        similarities = torch.mv(
         reference_features,
            query_features[0]
        )

        torch.topk(
            similarities,
            k=min(top_k, len(reference_paths))
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    print("Query images:", len(query_paths))
    print("Reference images:", len(reference_paths))
    print("Feature dimension:", query_features.shape[1])
    print("Ground-truth tolerance:", GROUND_TRUTH_TOLERANCE)
    print("Device:", DEVICE)

    records = []
    total_correct_at_1 = 0
    total_correct_at_5 = 0
    total_retrieval_time = 0.0

    # Evaluate every query image
    for i in range(len(query_paths)):

        query_feature = query_features[i]

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        # Cosine similarity (descriptors are normalized)
        similarities = torch.mv(
            reference_features,
            query_feature
        )

        scores, indices = torch.topk(
            similarities,
            k=k
        )

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        total_retrieval_time += elapsed_time

        retrieved_paths = [
            reference_paths[index.item()]
            for index in indices
        ]

        retrieved_scores = [
            score.item()
            for score in scores
        ]

        # Check whether the top-ranked image is correct
        correct_at_1 = is_correct_match(
            query_paths[i],
            retrieved_paths[0]
        )

        # Check whether any of the top five is correct
        correct_at_5 = any(
            is_correct_match(
                query_paths[i],
                retrieved_path
            )
            for retrieved_path in retrieved_paths
        )

        total_correct_at_1 += int(correct_at_1)
        total_correct_at_5 += int(correct_at_5)

        records.append({

            "query_image": query_paths[i],

            "query_frame": get_frame_number(
                query_paths[i]
            ),

            "best_match": retrieved_paths[0],

            "best_match_frame": get_frame_number(
                retrieved_paths[0]
            ),

            "best_similarity": retrieved_scores[0],

            "correct_at_1": correct_at_1,

            "correct_at_5": correct_at_5,

            "retrieval_time_ms": elapsed_time * 1000,

            "top_5_matches": "; ".join(
                retrieved_paths
            ),

            "top_5_similarities": "; ".join(
                f"{score:.4f}"
                for score in retrieved_scores
            )
        })

    # Calculate metrics
    total_queries = len(query_paths)

    recall_at_1 = (
        total_correct_at_1 / total_queries
    ) * 100

    recall_at_5 = (
        total_correct_at_5 / total_queries
    ) * 100

    average_time_ms = (
        total_retrieval_time / total_queries
    ) * 1000

    # Display results
    print("\nEvaluation Results")
    print("-" * 40)

    print(
        f"Recall@1: {recall_at_1:.2f}%"
    )

    print(
        f"Recall@5: {recall_at_5:.2f}%"
    )

    print(
        f"Average retrieval time: {average_time_ms:.4f} ms"
    )

    print(
        f"Total queries: {total_queries}"
    )

    # Save individual query results
    os.makedirs(RESULT_DIR, exist_ok=True)

    details_df = pd.DataFrame(records)

    details_filename = (
        f"{query_sequence}_to_{reference_sequence}_details.csv"
    )

    details_path = os.path.join(
        RESULT_DIR,
        details_filename
    )

    details_df.to_csv(
        details_path,
        index=False
    )

    print("\nDetailed results saved:", details_path)

    return {
        "experiment": (
            f"{query_sequence} -> {reference_sequence}"
        ),

        "query_sequence": query_sequence,

        "reference_sequence": reference_sequence,

        "total_queries": total_queries,

        "recall_at_1": recall_at_1,

        "recall_at_5": recall_at_5,

        "average_retrieval_time_ms": average_time_ms
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("PLACE RECOGNITION EVALUATION")
    print("=" * 60)

    print("Using device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    summary_results = []

    for query_sequence, reference_sequence in EXPERIMENTS:

        result = evaluate(
            query_sequence=query_sequence,
            reference_sequence=reference_sequence
        )

        summary_results.append(result)

    # Save combined summary
    summary_df = pd.DataFrame(summary_results)

    summary_path = os.path.join(
        RESULT_DIR,
        "evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print(
        summary_df[
            [
                "experiment",
                "recall_at_1",
                "recall_at_5",
                "average_retrieval_time_ms"
            ]
        ].to_string(index=False)
    )

    print("\nSummary saved:", summary_path)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
