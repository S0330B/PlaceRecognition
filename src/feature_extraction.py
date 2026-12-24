
import os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

from model import PlaceRecognitionModel


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DATA_DIR = "data"
FEATURE_DIR = "features"
MODEL_DIR = "models"

SEQUENCES = [
    "day_left",
    "day_right",
    "night_right"
]

BATCH_SIZE = 32

IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp"
)

CHECKPOINT_PATH = os.path.join(
    MODEL_DIR,
    "resnet18_place_recognition.pth"
)


# ============================================================
# DATASET
# ============================================================

class PlaceDataset(Dataset):

    def __init__(self, image_paths):

        self.image_paths = image_paths

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        path = self.image_paths[index]

        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        return image, path


# ============================================================
# MAIN FEATURE EXTRACTION
# ============================================================

def main():

    os.makedirs(FEATURE_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Initialize model with pretrained ResNet18
    model = PlaceRecognitionModel().to(device)
    model.eval()

    # Save model checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "ResNet18",
            "feature_dimension": 512,
            "pretrained": True
        },
        CHECKPOINT_PATH
    )

    print("\nModel checkpoint saved:", CHECKPOINT_PATH)

    # Extract features from each sequence
    for sequence in SEQUENCES:

        sequence_dir = os.path.join(
            DATA_DIR,
            sequence
        )

        if not os.path.isdir(sequence_dir):
            raise FileNotFoundError(
                f"Dataset directory not found: {sequence_dir}"
            )

        image_paths = sorted([
            os.path.join(sequence_dir, filename)
            for filename in os.listdir(sequence_dir)
            if filename.lower().endswith(IMAGE_EXTENSIONS)
        ])

        if not image_paths:
            raise RuntimeError(
                f"No images found in {sequence_dir}"
            )

        dataset = PlaceDataset(image_paths)

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda")
        )

        all_features = []
        all_paths = []

        print(f"\nExtracting features: {sequence}")
        print("Images:", len(dataset))

        with torch.inference_mode():

            for images, paths in tqdm(loader):

                images = images.to(device)

                features = model(images)

                all_features.append(
                    features.cpu()
                )

                all_paths.extend(paths)

        features = torch.cat(
            all_features,
            dim=0
        )

        output_path = os.path.join(
            FEATURE_DIR,
            f"{sequence}_features.pt"
        )

        torch.save(
            {
                "features": features,
                "paths": all_paths,
                "sequence": sequence
            },
            output_path
        )

        print("Saved:", output_path)
        print("Feature shape:", tuple(features.shape))

    print("\nFeature extraction completed!")


if __name__ == "__main__":
    main()
