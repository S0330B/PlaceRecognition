
import os
import torch
import matplotlib.pyplot as plt

from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_DIR = "features"

DEFAULT_REFERENCE = "day_right"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# LOAD FEATURE DESCRIPTORS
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

    return features, paths


# ============================================================
# COSINE SIMILARITY RETRIEVAL
# ============================================================

def retrieve(
    query_sequence,
    query_index,
    reference_sequence=DEFAULT_REFERENCE,
    top_k=5
):

    query_features, query_paths = load_features(
        query_sequence
    )

    reference_features, reference_paths = load_features(
        reference_sequence
    )

    if query_index < 0 or query_index >= len(query_paths):
        raise IndexError("Invalid query image index.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_feature = query_features[
        query_index
    ].unsqueeze(0)

    # Both descriptor sets are L2-normalized.
    # Their dot product gives cosine similarity.
    similarities = torch.mm(
        query_feature,
        reference_features.T
    ).squeeze(0)

    k = min(top_k, len(reference_paths))

    scores, indices = torch.topk(
        similarities,
        k=k
    )

    results = []

    for score, index in zip(scores, indices):

        results.append({
            "image_path": reference_paths[index.item()],
            "similarity": score.item(),
            "index": index.item()
        })

    return {
        "query_path": query_paths[query_index],
        "query_sequence": query_sequence,
        "reference_sequence": reference_sequence,
        "matches": results
    }


# ============================================================
# DISPLAY RETRIEVAL RESULTS
# ============================================================

def show_matches(results):

    matches = results["matches"]

    total_images = len(matches) + 1

    fig, axes = plt.subplots(
        1,
        total_images,
        figsize=(4 * total_images, 5)
    )

    # Query image
    query_image = Image.open(
        results["query_path"]
    ).convert("RGB")

    axes[0].imshow(query_image)
    axes[0].set_title("Query Image")
    axes[0].axis("off")

    # Retrieved images
    for i, match in enumerate(matches):

        image = Image.open(
            match["image_path"]
        ).convert("RGB")

        axes[i + 1].imshow(image)

        axes[i + 1].set_title(
            f"Rank {i + 1}\n"
            f"Similarity: {match['similarity']:.4f}"
        )

        axes[i + 1].axis("off")

    plt.suptitle(
        f"{results['query_sequence']} "
        f"→ {results['reference_sequence']}"
    )

    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    # Example:
    # Find the five most similar day_right images
    # for image 50 from night_right.

    results = retrieve(
        query_sequence="night_right",
        query_index=50,
        reference_sequence="day_right",
        top_k=5
    )

    print("\nQuery:", results["query_path"])

    print("\nTop Retrieved Matches:")

    for rank, match in enumerate(
        results["matches"],
        start=1
    ):

        print(
            f"Rank {rank}: "
            f"{match['image_path']} | "
            f"Similarity: {match['similarity']:.4f}"
        )

    show_matches(results)
