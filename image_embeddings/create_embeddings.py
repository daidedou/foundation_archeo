import sys
sys.path.append(".")
import os
import numpy as np
import json
import torch
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

try:
    import mask_dataset
    MASK_DATASET_AVAILABLE = True
except ImportError:
    mask_dataset = None
    MASK_DATASET_AVAILABLE = False

# Try importing optional dependencies
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("Warning: timm not available. Install with: pip install timm")

try:
    from transformers import pipeline, AutoImageProcessor, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not fully available")

try:
    import clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: clip not available. Install with: pip install git+https://github.com/openai/CLIP.git")

'''
Preprocessing transforms for different model families
'''
TARGET_SIZE = 14 * 90  # Default size for DINO models

# DINO-specific transform
TRANSFORM_DINO = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(123.675, 116.28, 103.53),
            std=(58.395, 57.12, 57.375),
        ),
    ])

# Standard ImageNet normalization (used by most timm models)
TRANSFORM_IMAGENET = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

def PIL_to_dino_tensor(image: "PIL.Image.Image", center_of_mask: tuple, target_size: int = TARGET_SIZE) -> torch.Tensor:
    """
    Converts a PIL Image to a DINO-compatible tensor.

    The function resizes the input image so that both width and height are multiples of 14,
    applies the DINO-specific transformation (resize, normalization, etc.), and adds a batch dimension.

    Args:
        image (PIL.Image.Image): The input image to be converted.
        center_of_mask (tuple): Center point (x, y) for cropping.
        target_size (int): Target size for resizing.

    Returns:
        torch.Tensor: The transformed image tensor with shape (1, C, H, W), ready for DINO models.
    """
    smallest_side = min(image.width, image.height)
    nose_loc_x, nose_loc_y = center_of_mask
    left = nose_loc_x - smallest_side // 2
    upper = nose_loc_y - smallest_side // 2
    right = nose_loc_x + smallest_side // 2
    lower = nose_loc_y + smallest_side // 2
    image = image.crop((left, upper, right, lower))
    image = image.resize((target_size, target_size))
    image = TRANSFORM_DINO(image)
    return image.unsqueeze(0)

def PIL_to_imagenet_tensor(image: "PIL.Image.Image", center_of_mask: tuple, target_size: int = 224) -> torch.Tensor:
    """
    Converts a PIL Image to ImageNet-normalized tensor (used by most timm models).

    Args:
        image (PIL.Image.Image): The input image to be converted.
        center_of_mask (tuple): Center point (x, y) for cropping.
        target_size (int): Target size for resizing (default 224).

    Returns:
        torch.Tensor: The transformed image tensor with shape (1, C, H, W).
    """
    smallest_side = min(image.width, image.height)
    nose_loc_x, nose_loc_y = center_of_mask
    left = nose_loc_x - smallest_side // 2
    upper = nose_loc_y - smallest_side // 2
    right = nose_loc_x + smallest_side // 2
    lower = nose_loc_y + smallest_side // 2
    image = image.crop((left, upper, right, lower))
    image = image.resize((target_size, target_size))
    image = TRANSFORM_IMAGENET(image)
    return image.unsqueeze(0)

class ModelWrapper:
    """Wrapper class to handle different model types with unified interface."""
    
    def __init__(self, model_type, model_name, model_config):
        self.model_type = model_type
        self.model_name = model_name
        self.config = model_config
        self.model = None
        self.preprocessor = None
        self._load_model()
    
    def _load_model(self):
        """Load the model based on its type."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if self.model_type == 'dinov2':
            # DINOv2 via torch.hub
            self.model = eval(self.config['load_string']).to(device)
            self.model.eval()
            self.preprocessor = lambda img, center: PIL_to_dino_tensor(
                img, center, target_size=self.config.get('target_size', TARGET_SIZE)
            )
        
        elif self.model_type == 'timm':
            if not TIMM_AVAILABLE:
                raise ImportError("timm is required for timm models. Install with: pip install timm")
            # timm models
            self.model = timm.create_model(
                self.config['model_name'],
                pretrained=True,
                num_classes=0,  # Remove classifier head to get features
            ).to(device)
            self.model.eval()
            target_size = self.config.get('target_size', 224)
            self.preprocessor = lambda img, center: PIL_to_imagenet_tensor(
                img, center, target_size=target_size
            )
        
        elif self.model_type == 'transformers':
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("transformers is required for HuggingFace models")
            # HuggingFace transformers models
            model_name = self.config['model_name']
            self.model = AutoModel.from_pretrained(model_name).to(device)
            self.model.eval()
            self.image_processor = AutoImageProcessor.from_pretrained(model_name)
            # For transformers, we use their processor
            # Special handling for DINOv3 which uses 518x518
            model_name_lower = model_name.lower()
            is_dinov3 = 'dinov2' in model_name_lower or 'dinov3' in model_name_lower
            
            def preprocess(img, center):
                smallest_side = min(img.width, img.height)
                nose_loc_x, nose_loc_y = center
                left = nose_loc_x - smallest_side // 2
                upper = nose_loc_y - smallest_side // 2
                right = nose_loc_x + smallest_side // 2
                lower = nose_loc_y + smallest_side // 2
                img = img.crop((left, upper, right, lower))
                
                # DINOv3 models use 518x518, others use target_size
                if is_dinov3:
                    img = img.resize((518, 518))
                else:
                    target_size = self.config.get('target_size', 224)
                    img = img.resize((target_size, target_size))
                
                inputs = self.image_processor(img, return_tensors="pt")
                return {k: v.to(device) for k, v in inputs.items()}
            self.preprocessor = preprocess
        
        elif self.model_type == 'clip':
            if not CLIP_AVAILABLE:
                raise ImportError("clip is required for CLIP models. Install with: pip install git+https://github.com/openai/CLIP.git")
            # CLIP models from OpenAI
            clip_model_name = self.config.get('model_name', 'ViT-L/14')  # Default to largest standard CLIP
            self.model, self.clip_preprocess = clip.load(clip_model_name, device=device)
            self.model.eval()
            # CLIP preprocessing function
            def preprocess(img, center):
                smallest_side = min(img.width, img.height)
                nose_loc_x, nose_loc_y = center
                left = nose_loc_x - smallest_side // 2
                upper = nose_loc_y - smallest_side // 2
                right = nose_loc_x + smallest_side // 2
                lower = nose_loc_y + smallest_side // 2
                img = img.crop((left, upper, right, lower))
                # CLIP preprocess handles resizing and normalization
                img_tensor = self.clip_preprocess(img).unsqueeze(0)
                return img_tensor.to(device)
            self.preprocessor = preprocess
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def get_embedding(self, image_tensor):
        """Get embedding from the model."""
        device = next(self.model.parameters()).device  # Get device from model
        
        if self.model_type == 'transformers':
            # HuggingFace models - image_tensor is already a dict with device set
            # But ensure all values are on the correct device
            image_tensor = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                           for k, v in image_tensor.items()}
            with torch.no_grad():
                outputs = self.model(**image_tensor)
                # Get CLS token or pooler output
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    embedding = outputs.pooler_output
                elif hasattr(outputs, 'last_hidden_state'):
                    # Use CLS token (first token)
                    embedding = outputs.last_hidden_state[:, 0, :]
                else:
                    embedding = outputs[0]
                # Ensure 2D: (batch_size, features)
                if embedding.dim() == 1:
                    embedding = embedding.unsqueeze(0)
                return embedding
        elif self.model_type == 'clip':
            # CLIP models - use encode_image method
            if isinstance(image_tensor, torch.Tensor):
                image_tensor = image_tensor.to(device)
            with torch.no_grad():
                embedding = self.model.encode_image(image_tensor)
                # CLIP returns normalized embeddings, we keep them as is
                # Ensure 2D: (batch_size, features)
                if embedding.dim() == 1:
                    embedding = embedding.unsqueeze(0)
                return embedding
        else:
            # DINOv2 and timm models - ensure tensor is on correct device
            if isinstance(image_tensor, torch.Tensor):
                image_tensor = image_tensor.to(device)
            with torch.no_grad():
                outputs = self.model(image_tensor)
                # Handle different output formats
                if isinstance(outputs, tuple):
                    embedding = outputs[0]
                else:
                    embedding = outputs
                # Ensure 2D: (batch_size, features)
                if embedding.dim() == 1:
                    embedding = embedding.unsqueeze(0)
                elif embedding.dim() > 2:
                    # For models that return spatial features, use global pooling
                    embedding = embedding.mean(dim=(2, 3)) if embedding.dim() == 4 else embedding.flatten(1)
                return embedding


@torch.no_grad()
def create_embeddings(dataloader, save_path="load_data/embeddings.npy", model_wrapper=None):
    """
    Computes and caches embeddings if they do not already exist.
    If the saved embeddings file exists, loads and returns it.
    
    Args:
        dataloader: Dataset iterator
        save_path: Path to save embeddings
        model_wrapper: ModelWrapper instance
    """
    # Check if embeddings already exist
    labels_path = f"{save_path.replace('.npy', '_labels.json')}"
    names_path = f"{save_path.replace('.npy', '_names.json')}"
    if save_path is not None and \
        os.path.exists(save_path) and \
        os.path.exists(labels_path) and \
        os.path.exists(names_path):
        print(f"Loading embeddings from {save_path}")
        embeddings = np.load(save_path)
        with open(labels_path, "r") as json_file:
            loaded_labels = json.load(json_file)
        with open(names_path, "r") as json_file:
            loaded_names = json.load(json_file)
        return loaded_labels, loaded_names, embeddings
    
    if model_wrapper is None:
        raise ValueError("model_wrapper must be provided")

    print("Embeddings not found, computing them...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    embeddings = []
    labels_map = {}
    name_map = {}
    index_in_embedding = 0
    
    with torch.no_grad():
        for i, (image, img_annot, keypts, label, sub_label, name) in enumerate(tqdm(dataloader)):
            if image is None or name is None or label is None: 
                continue
            
            if label not in labels_map:
                labels_map[label] = []
            labels_map[label].append(index_in_embedding)

            if name not in name_map:
                name_map[name] = []
            name_map[name].append(index_in_embedding)

            # Get crop center
            crop_center = keypts.get('nose', [])
            if len(crop_center) == 0: 
                crop_center = (image.width // 2, image.height // 2)
            else: 
                crop_center = crop_center[0]
            
            # Preprocess image
            image_tensor = model_wrapper.preprocessor(image, crop_center)
            
            # Get embedding (returns shape: [batch_size, features])
            embedding = model_wrapper.get_embedding(image_tensor)
            
            # Extract single embedding (remove batch dimension if present)
            if embedding.shape[0] == 1:
                embedding = embedding.squeeze(0)  # Shape: [features]
            else:
                embedding = embedding[0]  # Take first item if batch > 1
            
            embeddings.append(embedding.cpu().numpy())
            index_in_embedding += 1

    embeddings = np.vstack(embeddings)  # Stack all embeddings into a single array

    if save_path is not None:
        # Save embeddings to disk
        np.save(save_path, embeddings)
        # Save dictionary to a JSON file
        with open(labels_path, "w") as json_file:
            json.dump(labels_map, json_file)
        with open(names_path, "w") as json_file:
            json.dump(name_map, json_file)

        print(f"Embeddings saved to {save_path}")

    return labels_map, name_map, embeddings

# ============================================================================
# MODEL REGISTRY - Easy to modify list of models to evaluate
# ============================================================================
# Add or remove models here. Each model needs:
# - A unique name (used for folder naming)
# - model_type: 'dinov2', 'timm', or 'transformers'
# - model_config: Dictionary with model-specific configuration

MODEL_REGISTRY = {
    # DINOv2 models via Hugging Face transformers
    "dinov2_vitl14_reg": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "facebook/dinov2-large",
            "target_size": 518,
        }
    },
    "dinov2_vitb14_reg": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "facebook/dinov2-base",
            "target_size": 518,
        }
    },
    # "dinov2_vits14_reg": {
    #     "model_type": "dinov2",
    #     "model_config": {
    #         "load_string": "torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg')",
    #         "target_size": 14 * 90,
    #     }
    # },
    
    # ViT family via Hugging Face transformers
    "timm_vit_base_patch16_224": {
        "model_type": "timm",
        "model_config": {
            "model_name": "vit_base_patch16_224",
            "target_size": 224,
        }
    },
    "timm_vit_large_patch16_224": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "google/vit-large-patch16-224",
            "target_size": 224,
        }
    },
    # "timm_deit_base_distilled_patch16_224": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "deit_base_distilled_patch16_224",
    #         "target_size": 224,
    #     }
    # },
    # # EfficientNet family
    # "timm_efficientnet_b0": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "efficientnet_b0",
    #         "target_size": 224,
    #     }
    # },
    # "timm_efficientnet_b4": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "efficientnet_b4",
    #         "target_size": 224,
    #     }
    # },
    # # ResNet family
    # "timm_resnet50": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "resnet50",
    #         "target_size": 224,
    #     }
    # },
    # "timm_resnet101": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "resnet101",
    #         "target_size": 224,
    #     }
    # },
    # # ConvNeXt family
    # "timm_convnext_base": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "convnext_base",
    #         "target_size": 224,
    #     }
    # },
    # # Swin Transformer
    # "timm_swin_base_patch4_window7_224": {
    #     "model_type": "timm",
    #     "model_config": {
    #         "model_name": "swin_base_patch4_window7_224",
    #         "target_size": 224,
    #     }
    # },
    
    # # HuggingFace Transformers models
    # "hf_google_vit_base_patch16_224": {
    #     "model_type": "transformers",
    #     "model_config": {
    #         "model_name": "google/vit-base-patch16-224",
    #         "target_size": 224,
    #     }
    # },
    # "hf_microsoft_swin_base_patch4_window7_224": {
    #     "model_type": "transformers",
    #     "model_config": {
    #         "model_name": "microsoft/swin-base-patch4-window7-224",
    #         "target_size": 224,
    #     }
    # },
    
    # DINOv3 models (via HuggingFace Transformers) - Latest and largest
    # Note: DINOv3 models may be listed as "dinov2-*" on HuggingFace
    # Check https://huggingface.co/models?search=dinov2 for available models
    "hf_dinov3_large": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "facebook/dinov2-large",  # Large DINOv3 model (~300M params)
            "target_size": 518,  # DINOv3 uses 518x518 input size
        }
    },
    "hf_dinov3_giant": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "facebook/dinov2-giant",  # Giant DINOv3 model (~1.1B params) - largest available
            "target_size": 518,  # DINOv3 uses 518x518 input size
        }
    },
    
    # CLIP vision models via Hugging Face transformers
    "clip_vit_large_patch14": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "openai/clip-vit-large-patch14",
            "target_size": 224,
        }
    },
    "clip_vit_large_patch14_336": {
        "model_type": "transformers",
        "model_config": {
            "model_name": "openai/clip-vit-large-patch14-336",
            "target_size": 336,
        }
    },
}

# To add more models, simply add entries to MODEL_REGISTRY above.
# For timm models, see available models at: https://github.com/huggingface/pytorch-image-models
# For transformers models, see: https://huggingface.co/models?pipeline_tag=image-feature-extraction


def main():
    """
    Main function to generate embeddings for all image types and models.
    """
    if not MASK_DATASET_AVAILABLE:
        raise ImportError(
            "mask_dataset is required to run the full embedding pipeline. "
            "The module could not be imported."
        )

    image_types = ['high_res', 'low_res', 'render_normal', 'render_grey']
    
    print(f"Evaluating {len(MODEL_REGISTRY)} models on {len(image_types)} image types")
    print("=" * 80)
    
    for imgtype in image_types:
        print(f"\nProcessing image type: {imgtype}")
        print("-" * 80)
        
        for model_name, model_info in MODEL_REGISTRY.items():
            print(f"\n  Model: {model_name} ({model_info['model_type']})")
            
            try:
                # Create model wrapper
                model_wrapper = ModelWrapper(
                    model_type=model_info['model_type'],
                    model_name=model_name,
                    model_config=model_info['model_config']
                )
                
                # Create save directory with clear naming convention
                save_dir = f"embeddings/img_type_{imgtype}/model_{model_name}"
                os.makedirs(save_dir, exist_ok=True)
                
                # Load datasets
                train_dataset_pts = mask_dataset.ArcheImageDataset(
                    "curated_data/Train", 
                    imgtype=imgtype, 
                    transform=None, 
                    train_val=None
                )
                test_dataset_pts = mask_dataset.ArcheImageDataset(
                    "curated_data/Test", 
                    imgtype=imgtype, 
                    transform=None, 
                    train_val=None
                )
                
                # Generate embeddings
                print(f"    Generating train embeddings...")
                create_embeddings(
                    train_dataset_pts, 
                    save_path=os.path.join(save_dir, "embeddings_train.npy"),
                    model_wrapper=model_wrapper
                )
                
                print(f"    Generating test embeddings...")
                create_embeddings(
                    test_dataset_pts, 
                    save_path=os.path.join(save_dir, "embeddings_test.npy"),
                    model_wrapper=model_wrapper
                )
                
                # Clean up model to free memory
                del model_wrapper
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
                print(f"    ✓ Completed {model_name}")
                
            except Exception as e:
                print(f"    ✗ Error with {model_name}: {str(e)}")
                continue
    
    print("\n" + "=" * 80)
    print("Embedding generation complete!")


if __name__ == "__main__":
    main()
