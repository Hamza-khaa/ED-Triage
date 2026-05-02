"""
Imaging Agent — Integrated into the multi-agent triage pipeline.
Pipeline: Raw Image → CLAHE → DenseNet-121 → GradCAM → Structured output
"""

import torch
import torch.nn as nn
import torchxrayvision as xrv
import torchvision.transforms as transforms
import numpy as np
import cv2
import skimage.io
import os
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class ImagingAgent:
    """
    The Radiologist Agent.
    Conforms to the same interface as other agents: process(state) -> dict
    """

    def __init__(self):
        self.model = xrv.models.DenseNet(weights="densenet121-res224-chex")
        self.model.eval()

        self.severity_map = {
            "Atelectasis": "moderate",
            "Consolidation": "severe",
            "Pneumothorax": "critical",
            "Edema": "severe",
            "Effusion": "moderate",
            "Pneumonia": "severe",
            "Cardiomegaly": "moderate",
            "Lung Lesion": "severe",
            "Fracture": "moderate",
            "Lung Opacity": "moderate",
            "Enlarged Cardiomediastinum": "moderate",
            "Emphysema": "moderate",
            "Fibrosis": "moderate",
            "Hernia": "low",
            "Infiltration": "moderate",
            "Mass": "severe",
            "Nodule": "moderate",
            "Pleural_Thickening": "low",
        }

        self.severity_scores = {"low": 1, "moderate": 2, "severe": 3, "critical": 4}

        self.transform = transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(224)
        ])

        print("✓ Imaging Agent initialized (DenseNet-121 + CLAHE + GradCAM)")

    # =============================================================
    # process() — same interface as all other agents
    # =============================================================
    def process(self, state: dict) -> dict:
        """
        Called by the orchestrator when imaging files are uploaded.
        Analyzes each uploaded image and merges results into state.
        """
        uploaded_files = state.get('uploaded_files', [])
        image_extensions = ('.png', '.jpg', '.jpeg', '.dcm')

        image_files = [f for f in uploaded_files if any(f.lower().endswith(ext) for ext in image_extensions)]

        if not image_files:
            return {
                'imaging_results': None,
                'agents_completed': state.get('agents_completed', []) + ['imaging_skipped']
            }

        # Analyze all uploaded images (usually just 1 X-ray)
        all_results = []
        for img_path in image_files:
            if os.path.exists(img_path):
                result = self.analyze(img_path)
                all_results.append(result)

        if not all_results:
            return {
                'imaging_results': None,
                'agents_completed': state.get('agents_completed', []) + ['imaging_no_valid_files']
            }

        # Use the most severe result if multiple images
        primary_result = max(all_results, key=lambda r: r['overall_severity'])

        return {
            'imaging_results': primary_result,
            'agents_completed': state.get('agents_completed', []) + ['imaging']
        }

    # =============================================================
    # CLAHE Preprocessing
    # =============================================================
    def preprocess_clahe(self, img_array):
        if img_array.dtype != np.uint8:
            img_array = ((img_array - img_array.min()) /
                         (img_array.max() - img_array.min()) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img_array)

    # =============================================================
    # Full Inference Pipeline
    # =============================================================
    def analyze(self, img_path):
        img_raw = skimage.io.imread(img_path)

        if img_raw.ndim == 3:
            img_gray = cv2.cvtColor(img_raw, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img_raw

        original_for_display = img_gray.copy()
        img_enhanced = self.preprocess_clahe(img_gray)
        img_normalized = xrv.datasets.normalize(img_enhanced, 255)

        img_input = img_normalized[None, ...]
        img_input = self.transform(img_input)
        img_tensor = torch.from_numpy(img_input).unsqueeze(0).float()

        with torch.no_grad():
            output = self.model(img_tensor)

        findings = self._parse_findings(output[0])

        gradcam_path = None
        if findings["top_findings"]:
            top_pathology_idx = findings["top_findings"][0]["index"]
            gradcam_path = self._generate_gradcam(
                img_tensor, original_for_display, top_pathology_idx, img_path
            )

        return {
            "mode": "xray",
            "preprocessing": "CLAHE (clipLimit=2.0, tileGrid=8x8)",
            "findings": findings["top_findings"],
            "all_scores": findings["all_scores"],
            "overall_severity": findings["overall_severity"],
            "num_findings_above_threshold": findings["num_detected"],
            "gradcam_path": gradcam_path,
            "summary": findings["clinical_summary"],
            "model_info": {
                "architecture": "DenseNet-121",
                "weights": "densenet121-res224-chex",
                "training_data": "CheXpert (224K images)",
                "published_auc": 0.86
            }
        }

    # =============================================================
    # Parse Findings
    # =============================================================
    def _parse_findings(self, output_tensor, threshold=0.3):
        all_scores = {}
        detected = []

        for i, pathology in enumerate(self.model.pathologies):
            if pathology.strip() == "":
                continue
            prob = output_tensor[i].item()
            all_scores[pathology] = round(prob, 4)

            if prob > threshold:
                severity = self.severity_map.get(pathology, "moderate")
                detected.append({
                    "pathology": pathology,
                    "confidence": round(prob, 3),
                    "severity": severity,
                    "severity_score": self.severity_scores[severity],
                    "index": i
                })

        detected.sort(key=lambda x: x["confidence"], reverse=True)

        if not detected:
            overall_severity = 0
        else:
            weighted_sum = sum(d["severity_score"] * d["confidence"] for d in detected)
            weight_total = sum(d["confidence"] for d in detected)
            overall_severity = round(weighted_sum / weight_total, 2)

        if not detected:
            summary = "No significant pathology detected. Image appears normal."
        elif overall_severity >= 3:
            top_names = [d["pathology"] for d in detected[:3]]
            summary = f"CRITICAL: {', '.join(top_names)} detected with high confidence. Immediate review required."
        elif overall_severity >= 2:
            top_names = [d["pathology"] for d in detected[:3]]
            summary = f"ABNORMAL: {', '.join(top_names)} detected. Clinical correlation recommended."
        else:
            summary = "MILD: Minor findings detected. Routine follow-up suggested."

        return {
            "top_findings": detected[:5],
            "all_scores": all_scores,
            "num_detected": len(detected),
            "overall_severity": overall_severity,
            "clinical_summary": summary
        }

    # =============================================================
    # GradCAM Explainability
    # =============================================================
    def _generate_gradcam(self, img_tensor, original_img, target_index, img_path):
        try:
            target_layer = self.model.features.denseblock4.denselayer16.conv2

            class ModelWrapper(nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, x):
                    return self.model(x)

            wrapped_model = ModelWrapper(self.model)
            cam = GradCAM(model=wrapped_model, target_layers=[target_layer])

            grayscale_cam = cam(input_tensor=img_tensor, targets=None)
            grayscale_cam = grayscale_cam[0, :]

            original_resized = cv2.resize(original_img, (224, 224))
            original_normalized = original_resized.astype(np.float32) / 255.0

            if original_normalized.ndim == 2:
                original_3ch = np.stack([original_normalized] * 3, axis=-1)
            else:
                original_3ch = original_normalized

            cam_image = show_cam_on_image(original_3ch, grayscale_cam, use_rgb=True)

            output_dir = os.path.dirname(img_path)
            gradcam_filename = os.path.splitext(os.path.basename(img_path))[0] + "_gradcam.png"
            gradcam_path = os.path.join(output_dir, gradcam_filename)

            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(original_resized, cmap='gray')
            plt.title("Original X-ray")
            plt.axis('off')
            plt.subplot(1, 2, 2)
            plt.imshow(cam_image)
            plt.title("GradCAM: Where model is looking")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(gradcam_path, dpi=150, bbox_inches='tight')
            plt.close()

            return gradcam_path

        except Exception as e:
            print(f"GradCAM generation failed: {e}")
            return None
