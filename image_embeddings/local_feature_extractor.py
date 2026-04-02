import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from image_embeddings.create_embeddings import (
    CLIP_AVAILABLE,
    MODEL_REGISTRY,
    TIMM_AVAILABLE,
    TRANSFORMERS_AVAILABLE,
)

if TIMM_AVAILABLE:
    import timm

if TRANSFORMERS_AVAILABLE:
    from transformers import AutoImageProcessor, AutoModel

if CLIP_AVAILABLE:
    import clip


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class LocalFeatureExtractor:
    """
    Generic local feature extractor for the models in MODEL_REGISTRY.

    Pipeline:
    image -> patch tokens -> AnyUp or interpolation -> per-pixel features
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        load_upsampler: bool = True,
        q_chunk_size: int = 10,
    ) -> None:
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{model_name}'. Available models: {list(MODEL_REGISTRY.keys())}"
            )

        self.model_key = model_name
        self.model_info = MODEL_REGISTRY[model_name]
        self.model_type = self.model_info["model_type"]
        self.model_config = self.model_info["model_config"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.q_chunk_size = q_chunk_size

        self.model = None
        self.processor = None
        self.upsampler = None

        self._load_model()

        if load_upsampler:
            self.upsampler = torch.hub.load(
                "wimmerth/anyup",
                "anyup",
                trust_repo=True,
            ).to(self.device)
            self.upsampler.eval()

    def _load_model(self) -> None:
        if self.model_type == "dinov2":
            self.model = eval(self.model_config["load_string"]).to(self.device)
            self.model.eval()
        elif self.model_type == "timm":
            if not TIMM_AVAILABLE:
                raise ImportError("timm is required for timm models")
            self.model = timm.create_model(
                self.model_config["model_name"],
                pretrained=True,
                num_classes=0,
            ).to(self.device)
            self.model.eval()
        elif self.model_type == "transformers":
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("transformers is required for HuggingFace models")
            hf_model_name = self.model_config["model_name"]
            self.processor = AutoImageProcessor.from_pretrained(hf_model_name)
            self.model = AutoModel.from_pretrained(hf_model_name).to(self.device)
            self.model.eval()
        elif self.model_type == "clip":
            if not CLIP_AVAILABLE:
                raise ImportError(
                    "clip is required for CLIP models. Install with: "
                    "pip install git+https://github.com/openai/CLIP.git"
                )
            self.model, _ = clip.load(
                self.model_config.get("model_name", "ViT-L/14"),
                device=self.device,
            )
            self.model.eval()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _to_pil(self, image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if not isinstance(image, torch.Tensor):
            raise TypeError("image must be a PIL image or torch.Tensor")

        tensor = image.detach().cpu()
        if tensor.ndim != 3:
            raise ValueError("Expected image tensor with 3 dimensions")
        if tensor.shape[0] in (1, 3):
            chw = tensor
        elif tensor.shape[-1] in (1, 3):
            chw = tensor.permute(2, 0, 1)
        else:
            raise ValueError("Tensor image must be HWC or CHW with 1 or 3 channels")

        chw = chw.float()
        if chw.max() > 1.0:
            chw = chw / 255.0
        return TF.to_pil_image(chw.clamp(0.0, 1.0))

    def _normalize_tensor(
        self,
        image: Image.Image,
        size: int,
        mean: Tuple[float, float, float],
        std: Tuple[float, float, float],
    ) -> torch.Tensor:
        resized = image.resize((size, size), resample=Image.BICUBIC)
        tensor = TF.to_tensor(resized)
        tensor = TF.normalize(tensor, mean=mean, std=std)
        return tensor.unsqueeze(0).to(self.device)

    def _prepare_inputs(self, image) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Tuple[int, int]]:
        pil_image = self._to_pil(image)
        hr_tensor = TF.to_tensor(pil_image).unsqueeze(0).to(self.device)
        original_hw = (pil_image.height, pil_image.width)

        target_size = self.model_config.get("target_size", 224)

        if self.model_type == "transformers":
            resized = pil_image.resize((target_size, target_size), resample=Image.BICUBIC)
            processor_kwargs = {"images": resized, "return_tensors": "pt"}
            if self.processor is not None:
                processor_kwargs["do_resize"] = False
                processor_kwargs["do_center_crop"] = False
            inputs = self.processor(**processor_kwargs)
            inputs = {
                key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                for key, value in inputs.items()
            }
        elif self.model_type in {"dinov2", "timm"}:
            pixel_values = self._normalize_tensor(
                pil_image,
                size=target_size,
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            )
            inputs = {"pixel_values": pixel_values}
        elif self.model_type == "clip":
            pixel_values = self._normalize_tensor(
                pil_image,
                size=target_size,
                mean=CLIP_MEAN,
                std=CLIP_STD,
            )
            inputs = {"pixel_values": pixel_values}
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        return inputs, hr_tensor, original_hw

    def _get_patch_size(self) -> Optional[Tuple[int, int]]:
        if self.model_type == "transformers":
            patch_size = getattr(self.model.config, "patch_size", None)
            if isinstance(patch_size, int):
                return (patch_size, patch_size)
            if isinstance(patch_size, (tuple, list)) and len(patch_size) == 2:
                return tuple(patch_size)
        elif self.model_type == "timm":
            patch_size = getattr(getattr(self.model, "patch_embed", None), "patch_size", None)
            if isinstance(patch_size, int):
                return (patch_size, patch_size)
            if isinstance(patch_size, (tuple, list)) and len(patch_size) == 2:
                return tuple(patch_size)
        elif self.model_type == "clip":
            kernel_size = getattr(self.model.visual.conv1, "kernel_size", None)
            if isinstance(kernel_size, tuple):
                return kernel_size
        elif self.model_type == "dinov2":
            patch_size = getattr(getattr(self.model, "patch_embed", None), "patch_size", None)
            if isinstance(patch_size, int):
                return (patch_size, patch_size)
            if isinstance(patch_size, (tuple, list)) and len(patch_size) == 2:
                return tuple(patch_size)
        return None

    def _infer_grid_size(self, num_patches: int, input_hw: Tuple[int, int]) -> Tuple[int, int]:
        patch_size = self._get_patch_size()
        if patch_size is not None:
            grid_h = input_hw[0] // patch_size[0]
            grid_w = input_hw[1] // patch_size[1]
            if grid_h * grid_w == num_patches:
                return grid_h, grid_w

        grid_side = int(math.sqrt(num_patches))
        if grid_side * grid_side != num_patches:
            raise ValueError(
                f"Unable to infer patch grid from {num_patches} patches and input size {input_hw}"
            )
        return grid_side, grid_side

    def _split_sequence_tokens(
        self,
        tokens: torch.Tensor,
        num_prefix_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3:
            raise ValueError(f"Expected token tensor with shape [B, N, D], got {tokens.shape}")

        prefix_tokens = tokens[:, :num_prefix_tokens]
        patch_tokens = tokens[:, num_prefix_tokens:]
        global_feature = prefix_tokens[:, 0] if prefix_tokens.shape[1] > 0 else patch_tokens.mean(dim=1)
        return global_feature, patch_tokens

    def _extract_attention(
        self,
        attentions,
        num_prefix_tokens: int,
        attn_mode: str = "avg",
    ) -> torch.Tensor:
        last_attn = attentions[-1]
        cls_attn = last_attn[:, :, 0, num_prefix_tokens:]

        if attn_mode == "avg":
            return cls_attn.mean(dim=1)
        if attn_mode == "full":
            return cls_attn
        raise ValueError("attn_mode must be 'avg' or 'full'")

    def _first_available_tensor(self, outputs: Dict[str, torch.Tensor], *keys: str):
        for key in keys:
            value = outputs.get(key)
            if value is not None:
                return value
        return None

    def _extract_dinov2_tokens(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.model.forward_features(pixel_values)

        if isinstance(outputs, dict):
            patch_tokens = self._first_available_tensor(outputs, "x_norm_patchtokens", "x_patchtokens")
            global_feature = self._first_available_tensor(outputs, "x_norm_clstoken", "x_clstoken")
            if patch_tokens is not None:
                if global_feature is None:
                    global_feature = patch_tokens.mean(dim=1)
                return global_feature, patch_tokens

        if isinstance(outputs, torch.Tensor):
            num_registers = getattr(self.model, "num_register_tokens", 0)
            return self._split_sequence_tokens(outputs, num_prefix_tokens=1 + num_registers)

        raise ValueError("Unable to extract patch tokens from dinov2 model output")

    def _extract_timm_tokens(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.model.forward_features(pixel_values)

        if isinstance(outputs, dict):
            patch_tokens = self._first_available_tensor(outputs, "x_norm_patchtokens", "x_patchtokens")
            global_feature = self._first_available_tensor(outputs, "x_norm_clstoken", "x_clstoken")
            if patch_tokens is not None:
                if global_feature is None:
                    global_feature = patch_tokens.mean(dim=1)
                return global_feature, patch_tokens
            if "x" in outputs and isinstance(outputs["x"], torch.Tensor):
                outputs = outputs["x"]
            elif "last_hidden_state" in outputs and isinstance(outputs["last_hidden_state"], torch.Tensor):
                outputs = outputs["last_hidden_state"]

        if isinstance(outputs, torch.Tensor) and outputs.ndim == 3:
            num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 1)
            return self._split_sequence_tokens(outputs, num_prefix_tokens=num_prefix_tokens)

        tokens, _ = self._forward_timm_vit(pixel_values, return_attention=False)
        num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 1)
        return self._split_sequence_tokens(tokens, num_prefix_tokens=num_prefix_tokens)

    def _timm_pos_embed(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.model.patch_embed(pixel_values)
        if x.ndim == 4:
            x = x.flatten(2).transpose(1, 2)

        if hasattr(self.model, "_pos_embed"):
            x = self.model._pos_embed(x)
        else:
            prefix_tokens = []
            if getattr(self.model, "cls_token", None) is not None:
                prefix_tokens.append(self.model.cls_token.expand(x.shape[0], -1, -1))
            if getattr(self.model, "reg_token", None) is not None:
                prefix_tokens.append(self.model.reg_token.expand(x.shape[0], -1, -1))
            if prefix_tokens:
                x = torch.cat(prefix_tokens + [x], dim=1)
            if getattr(self.model, "pos_embed", None) is not None:
                x = x + self.model.pos_embed
            if hasattr(self.model, "pos_drop"):
                x = self.model.pos_drop(x)

        if hasattr(self.model, "patch_drop"):
            x = self.model.patch_drop(x)
        if hasattr(self.model, "norm_pre"):
            x = self.model.norm_pre(x)
        return x

    def _apply_timm_residual(self, block, x: torch.Tensor, branch: torch.Tensor, ls_attr: str, dp_attr: str):
        if hasattr(block, ls_attr):
            branch = getattr(block, ls_attr)(branch)
        if hasattr(block, dp_attr):
            branch = getattr(block, dp_attr)(branch)
        return x + branch

    def _compute_timm_attention(self, block, x: torch.Tensor):
        normed = block.norm1(x)
        attn_module = block.attn
        batch_size, num_tokens, embed_dim = normed.shape

        qkv = attn_module.qkv(normed)
        qkv = qkv.reshape(batch_size, num_tokens, 3, attn_module.num_heads, embed_dim // attn_module.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if hasattr(attn_module, "q_norm"):
            q = attn_module.q_norm(q)
        if hasattr(attn_module, "k_norm"):
            k = attn_module.k_norm(k)

        attn = (q * attn_module.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)

        attn_drop = attn_module.attn_drop(attn) if hasattr(attn_module, "attn_drop") else attn
        attended = attn_drop @ v
        attended = attended.transpose(1, 2).reshape(batch_size, num_tokens, embed_dim)
        attended = attn_module.proj(attended)
        if hasattr(attn_module, "proj_drop"):
            attended = attn_module.proj_drop(attended)

        return attn, attended

    def _forward_timm_vit(self, pixel_values: torch.Tensor, return_attention: bool = False):
        if not hasattr(self.model, "blocks") or not hasattr(self.model, "patch_embed"):
            raise ValueError("This timm model does not expose ViT-style blocks for local feature extraction.")

        x = self._timm_pos_embed(pixel_values)
        last_attention = None

        for block_index, block in enumerate(self.model.blocks):
            if return_attention and block_index == len(self.model.blocks) - 1:
                last_attention, attended = self._compute_timm_attention(block, x)
                x = self._apply_timm_residual(block, x, attended, "ls1", "drop_path1")

                mlp_out = block.mlp(block.norm2(x))
                x = self._apply_timm_residual(block, x, mlp_out, "ls2", "drop_path2")
            else:
                x = block(x)

        if hasattr(self.model, "norm"):
            x = self.model.norm(x)

        return x, last_attention

    def _extract_transformer_tokens(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.model(**inputs)

        tokens = outputs.last_hidden_state
        num_registers = getattr(self.model.config, "num_register_tokens", 0)
        return self._split_sequence_tokens(tokens, num_prefix_tokens=1 + num_registers)

    def _extract_transformer_attention(
        self,
        inputs: Dict[str, torch.Tensor],
        input_hw: Tuple[int, int],
        original_hw: Tuple[int, int],
        mode: str,
        attn_mode: str = "avg",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)

        num_registers = getattr(self.model.config, "num_register_tokens", 0)
        num_prefix_tokens = 1 + num_registers
        tokens = outputs.last_hidden_state
        _, patch_tokens = self._split_sequence_tokens(tokens, num_prefix_tokens=num_prefix_tokens)
        _, num_patches, _ = patch_tokens.shape
        grid_h, grid_w = self._infer_grid_size(num_patches, input_hw)

        attention = self._extract_attention(
            outputs.attentions,
            num_prefix_tokens=num_prefix_tokens,
            attn_mode=attn_mode,
        )

        if attn_mode == "avg":
            attention = attention.reshape(grid_h, grid_w)
            attn_tensor = attention.unsqueeze(0).unsqueeze(0)
        else:
            attention = attention.reshape(attention.shape[1], grid_h, grid_w)
            attn_tensor = attention.unsqueeze(0)

        interpolate_kwargs = {
            "size": original_hw,
            "mode": mode,
        }
        if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            interpolate_kwargs["align_corners"] = False

        pixel_attention = F.interpolate(attn_tensor, **interpolate_kwargs)[0]
        if attn_mode == "avg":
            pixel_attention = pixel_attention[0]

        return attention, pixel_attention

    def _extract_timm_attention(
        self,
        pixel_values: torch.Tensor,
        input_hw: Tuple[int, int],
        original_hw: Tuple[int, int],
        mode: str,
        attn_mode: str = "avg",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, attentions = self._forward_timm_vit(pixel_values, return_attention=True)
        if attentions is None:
            raise ValueError("Unable to extract attention from timm model")

        num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 1)
        num_patches = attentions.shape[-1] - num_prefix_tokens
        grid_h, grid_w = self._infer_grid_size(num_patches, input_hw)

        attention = self._extract_attention(
            [attentions],
            num_prefix_tokens=num_prefix_tokens,
            attn_mode=attn_mode,
        )

        if attn_mode == "avg":
            attention = attention.reshape(grid_h, grid_w)
            attn_tensor = attention.unsqueeze(0).unsqueeze(0)
        else:
            attention = attention.reshape(attention.shape[1], grid_h, grid_w)
            attn_tensor = attention.unsqueeze(0)

        interpolate_kwargs = {
            "size": original_hw,
            "mode": mode,
        }
        if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            interpolate_kwargs["align_corners"] = False

        pixel_attention = F.interpolate(attn_tensor, **interpolate_kwargs)[0]
        if attn_mode == "avg":
            pixel_attention = pixel_attention[0]

        return attention, pixel_attention

    def _extract_clip_tokens(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        visual = self.model.visual

        with torch.no_grad():
            pixel_values = pixel_values.to(dtype=visual.conv1.weight.dtype)
            x = visual.conv1(pixel_values)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

            class_token = visual.class_embedding.to(x.dtype)
            class_token = class_token.unsqueeze(0).unsqueeze(0).expand(x.shape[0], -1, -1)
            x = torch.cat([class_token, x], dim=1)

            x = x + visual.positional_embedding.to(x.dtype)
            x = visual.ln_pre(x)

            x = x.permute(1, 0, 2)
            x = visual.transformer(x)
            x = x.permute(1, 0, 2)

            if hasattr(visual, "ln_post") and visual.ln_post is not None:
                x = visual.ln_post(x)

            if getattr(visual, "proj", None) is not None:
                x = x @ visual.proj

        return self._split_sequence_tokens(x, num_prefix_tokens=1)

    def _extract_patch_tokens(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        pixel_values = inputs["pixel_values"]
        input_hw = tuple(pixel_values.shape[-2:])

        if self.model_type == "dinov2":
            global_feature, patch_tokens = self._extract_dinov2_tokens(pixel_values)
        elif self.model_type == "timm":
            global_feature, patch_tokens = self._extract_timm_tokens(pixel_values)
        elif self.model_type == "transformers":
            global_feature, patch_tokens = self._extract_transformer_tokens(inputs)
        elif self.model_type == "clip":
            global_feature, patch_tokens = self._extract_clip_tokens(pixel_values)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        return global_feature, patch_tokens, input_hw

    def _upsample_patch_features(
        self,
        patch_features: torch.Tensor,
        hr_tensor: torch.Tensor,
        original_hw: Tuple[int, int],
        mode: str,
        q_chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        if self.upsampler is not None:
            upsampler_dtype = next(self.upsampler.parameters()).dtype
            hr_tensor = hr_tensor.to(dtype=upsampler_dtype)
            patch_features = patch_features.to(dtype=upsampler_dtype)
            effective_q_chunk_size = self.q_chunk_size if q_chunk_size is None else q_chunk_size
            with torch.no_grad():
                pixel_features = self.upsampler(
                    hr_tensor,
                    patch_features,
                    q_chunk_size=effective_q_chunk_size,
                )[0]
            return pixel_features.permute(1, 2, 0)

        interpolate_kwargs = {
            "size": original_hw,
            "mode": mode,
        }
        if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            interpolate_kwargs["align_corners"] = False

        pixel_features = F.interpolate(patch_features, **interpolate_kwargs)[0]
        return pixel_features.permute(1, 2, 0)

    def extract_features(
        self,
        image,
        mode: str = "bilinear",
        output: str = "features",
        attn_mode: str = "avg",
        q_chunk_size: Optional[int] = None,
    ):
        inputs, hr_tensor, original_hw = self._prepare_inputs(image)
        global_feature, patch_tokens, input_hw = self._extract_patch_tokens(inputs)

        batch_size, num_patches, dim = patch_tokens.shape
        grid_h, grid_w = self._infer_grid_size(num_patches, input_hw)

        patch_features = patch_tokens.reshape(batch_size, grid_h, grid_w, dim).permute(0, 3, 1, 2)
        pixel_features = self._upsample_patch_features(
            patch_features=patch_features,
            hr_tensor=hr_tensor,
            original_hw=original_hw,
            mode=mode,
            q_chunk_size=q_chunk_size,
        )

        patch_grid = patch_features[0].permute(1, 2, 0)
        global_feature = global_feature.squeeze(0)

        attention = None
        pixel_attention = None
        if output in {"attention", "all"}:
            if self.model_type == "transformers":
                attention, pixel_attention = self._extract_transformer_attention(
                    inputs=inputs,
                    input_hw=input_hw,
                    original_hw=original_hw,
                    mode=mode,
                    attn_mode=attn_mode,
                )
            elif self.model_type == "timm":
                attention, pixel_attention = self._extract_timm_attention(
                    pixel_values=inputs["pixel_values"],
                    input_hw=input_hw,
                    original_hw=original_hw,
                    mode=mode,
                    attn_mode=attn_mode,
                )
            else:
                raise NotImplementedError(
                    "Attention extraction is currently supported for 'transformers' and ViT-style 'timm' models."
                )

        if output == "features":
            return pixel_features, patch_grid, global_feature

        if output == "attention":
            return pixel_attention

        if output == "all":
            return {
                "pixel_features": pixel_features,
                "patch_features": patch_grid,
                "global_feature": global_feature,
                "attention": attention,
                "pixel_attention": pixel_attention,
                "grid_size": (grid_h, grid_w),
                "model_name": self.model_key,
            }

        raise ValueError("output must be 'features', 'attention', or 'all'")

    def extract_pixel_features(self, image, mode: str = "bilinear") -> torch.Tensor:
        pixel_features, _, _ = self.extract_features(image=image, mode=mode, output="features")
        return pixel_features
