import io
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from PIL import Image, ImageOps, UnidentifiedImageError
import torch
import torch.nn as nn
from torchvision import transforms

from app.models.cnn import WasteCNN
from app.models.mobilenet import WasteMobileNetV2

# Allowed image MIME types and formats
ALLOWED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB

# Standard ImageNet RGB normalization constants
NORMALIZE_MEAN: List[float] = [0.485, 0.456, 0.406]
NORMALIZE_STD: List[float] = [0.229, 0.224, 0.225]


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation (oversized, corrupt, wrong type)."""
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ModelNotReadyError(Exception):
    """Raised when an inference request is dispatched but the model is unavailable."""
    def __init__(self, message: str = "AI Model is currently unavailable", status_code: int = 503):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class InferenceService:
    """
    Singleton service managing the lifecycle, preprocessing, and execution
    of the waste classification neural network (MobileNetV2 or WasteCNN).
    """

    def __init__(self, checkpoint_path: Optional[str] = None):
        # Default: MobileNetV2 if available, otherwise WasteCNN
        default_ckpt = "ml/artifacts/mobilenet_best.pth"
        if not Path(default_ckpt).exists() and not (Path("..") / default_ckpt).exists():
            default_ckpt = "ml/artifacts/best_model.pth"

        self.checkpoint_path = Path(
            checkpoint_path
            or os.getenv("MODEL_CHECKPOINT_PATH", default_ckpt)
        )
        self.model: Optional[nn.Module] = None
        self.model_name: str = "MobileNetV2"
        self.device: torch.device = torch.device("cpu")
        self.classes: List[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class: Dict[int, str] = {i: c for i, c in enumerate(self.classes)}
        self.is_ready: bool = False
        self.load_error: Optional[str] = None

        # Default transform (MobileNetV2 standard)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ])

    def detect_device(self) -> torch.device:
        """Determines optimal inference accelerator (MPS -> CUDA -> CPU)."""
        if torch.backends.mps.is_available():
            try:
                test_tensor = torch.zeros(1, device="mps")
                del test_tensor
                return torch.device("mps")
            except Exception:
                return torch.device("cpu")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def load_model(self, custom_path: Optional[str] = None) -> bool:
        """
        Loads the trained model weights into memory.
        Supports both MobileNetV2 and WasteCNN checkpoints seamlessly.
        """
        target_path = Path(custom_path) if custom_path else self.checkpoint_path

        if not target_path.exists():
            alt_path = Path("..") / target_path
            if alt_path.exists():
                target_path = alt_path.resolve()
            else:
                self.load_error = f"Checkpoint file not found at: {target_path}"
                self.is_ready = False
                print(f"[InferenceService] Warning: {self.load_error}")
                return False

        try:
            self.device = self.detect_device()
            checkpoint = torch.load(target_path, map_location=self.device, weights_only=False)

            # Restore class list from trained checkpoint
            if "classes" in checkpoint:
                self.classes = checkpoint["classes"]
                self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
                self.idx_to_class = {i: c for i, c in enumerate(self.classes)}

            num_classes = len(self.classes)
            self.model_name = checkpoint.get("model_name", "WasteCNN")

            # Initialize architecture and preprocessing appropriate for the model
            if self.model_name == "MobileNetV2":
                self.model = WasteMobileNetV2(num_classes=num_classes).to(self.device)
                self.transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
                ])
            else:
                self.model = WasteCNN(num_classes=num_classes).to(self.device)
                self.transform = transforms.Compose([
                    transforms.Resize((128, 128)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
                ])

            # Load trained weights
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()

            self.is_ready = True
            self.load_error = None
            print(
                f"[InferenceService] {self.model_name} loaded successfully from {target_path} "
                f"on device: {self.device} ({len(self.classes)} classes)"
            )
            return True
        except Exception as e:
            self.is_ready = False
            self.load_error = f"Failed to load checkpoint: {str(e)}"
            print(f"[InferenceService] Error: {self.load_error}")
            return False

    def preprocess_image(self, file_bytes: bytes) -> torch.Tensor:
        """
        Validates raw image bytes and transforms them into an inference tensor.
        Enforces size limits, content checks, EXIF orientation, and normalization.
        """
        if not file_bytes or len(file_bytes) == 0:
            raise ImageValidationError("Uploaded image file is empty", status_code=400)

        if len(file_bytes) > MAX_FILE_SIZE_BYTES:
            raise ImageValidationError(
                f"Image size exceeds the maximum allowed limit of 5 MB ({len(file_bytes)} bytes)",
                status_code=413,
            )

        try:
            image_stream = io.BytesIO(file_bytes)
            image = Image.open(image_stream)
            image.verify()

            # Re-read image stream after verify()
            image_stream.seek(0)
            image = Image.open(image_stream)

            # Format check
            image_format = image.format
            if not image_format or image_format.upper() not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{image_format}'. Allowed: {', '.join(sorted(ALLOWED_FORMATS))}",
                    status_code=400,
                )

            # Auto-orient based on camera EXIF tags
            image = ImageOps.exif_transpose(image)

            # Convert to RGB (strips alpha channel if PNG)
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Generate dual-scale views:
            # 1. Global overview (captures large objects and scene context)
            tensor_global = self.transform(image)

            # 2. Central subject focus (crops central 65% to suppress edge clutter in mobile photos)
            w, h = image.size
            cw, ch = int(w * 0.65), int(h * 0.65)
            x1, y1 = (w - cw) // 2, (h - ch) // 2
            center_crop = image.crop((x1, y1, x1 + cw, y1 + ch))
            tensor_focus = self.transform(center_crop)

            # Batch both views for single-pass parallel inference
            batch_tensor = torch.stack([tensor_global, tensor_focus])
            return batch_tensor.to(self.device)

        except ImageValidationError:
            raise
        except UnidentifiedImageError:
            raise ImageValidationError(
                "Unable to identify image. The file appears to be corrupted or not a valid image.",
                status_code=400,
            )
        except Exception as e:
            raise ImageValidationError(f"Invalid image content: {str(e)}", status_code=400)

    def predict(self, file_bytes: bytes) -> Dict[str, Any]:
        """
        Executes end-to-end classification on the uploaded image bytes.
        Returns predicted class, confidence, and full softmax probability breakdown.
        """
        if not self.is_ready or self.model is None:
            raise ModelNotReadyError(
                f"Inference model is not initialized or ready. Details: {self.load_error or 'Weights missing'}"
            )

        input_tensor = self.preprocess_image(file_bytes)

        with torch.inference_mode():
            logits = self.model(input_tensor)
            if logits.ndim > 1 and logits.size(0) > 1:
                # Multi-scale fusion: blend global view (40%) and center focus view (60%)
                blended_logits = 0.40 * logits[0] + 0.60 * logits[1]
            else:
                blended_logits = logits.squeeze(0) if logits.ndim > 1 else logits

            probabilities = torch.softmax(blended_logits, dim=0)
            conf_val, pred_idx = torch.max(probabilities, dim=0)

        predicted_class = self.idx_to_class[pred_idx.item()]
        confidence = float(conf_val.item())

        prob_dict = {
            self.idx_to_class[i]: round(float(probabilities[i].item()), 4)
            for i in range(len(self.classes))
        }

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": prob_dict,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns the readiness state and diagnostics of the model."""
        return {
            "status": "ready" if self.is_ready else "unavailable",
            "model_name": self.model_name,
            "device": str(self.device) if self.is_ready else None,
            "classes": self.classes if self.is_ready else None,
            "num_classes": len(self.classes) if self.is_ready else None,
            "checkpoint_loaded": self.is_ready,
            "message": "Model is operational and ready for inference" if self.is_ready else self.load_error,
        }


# Singleton service instance to be shared across API requests
inference_service = InferenceService()
