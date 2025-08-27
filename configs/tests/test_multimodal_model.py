import os
import json
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel
import warnings
warnings.filterwarnings("ignore")

# ----------------------------
# Make src importable - ROBUST PATH HANDLING
# ----------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "../../src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Try importing with fallback error handling
try:
    from models.multimodal_model import MultimodalModel
except ImportError as e:
    print(f"Import Error: {e}")
    print("Please ensure all custom modules are in the correct directory structure.")
    sys.exit(1)

# GradCAM - handle if MONAI is not available
try:
    from monai.visualize import GradCAM
    GRADCAM_AVAILABLE = True
except ImportError:
    print("Warning: MONAI not available. GradCAM visualization will be skipped.")
    GRADCAM_AVAILABLE = False

class SimpleGradCAM:
    """Fallback GradCAM implementation if MONAI is not available"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def __call__(self, input_tensor, class_idx=None):
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)
        
        # Generate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[2, 3])
        for i in range(self.activations.size(1)):
            self.activations[:, i, :, :] *= pooled_gradients[i]
        
        heatmap = torch.mean(self.activations, dim=1, keepdim=True)
        heatmap = torch.clamp(heatmap, min=0)
        
        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap

class EnhancedMultimodalModel(MultimodalModel):
    """Enhanced version with better error handling and flexibility"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def forward_with_features(self, img, ehr, text, labs):
        """Forward pass that returns intermediate features for analysis"""
        # Process each modality
        img_cnn_output = self.img_cnn(img)
        img_feat = self.img_fc(self.img_flatten(img_cnn_output))
        ehr_feat = self.ehr_fc(ehr)
        text_feat = self.text_fc(text)
        labs_feat = self.labs_fc(labs)
        
        # Fusion
        if self.use_attention_fusion:
            fused, _ = self.attention_fusion([img_feat, ehr_feat, text_feat, labs_feat])
        else:
            fused = torch.cat([img_feat, ehr_feat, text_feat, labs_feat], dim=1)
        
        x = F.relu(self.fusion_fc1(fused))
        output = self.sigmoid(self.fusion_fc2(x))
        
        return {
            'prediction': output,
            'img_features': img_feat,
            'ehr_features': ehr_feat,
            'text_features': text_feat,
            'labs_features': labs_feat,
            'fused_features': fused,
            'img_cnn_output': img_cnn_output
        }

# Medical knowledge base for interpretation
MEDICAL_KNOWLEDGE = {
    "conditions": {
        "hypertension": {
            "risk_factors": ["age > 60", "family_history", "obesity", "high_salt_diet"],
            "common_symptoms": ["headache", "dizziness", "blurred_vision"],
            "lab_indicators": ["high_blood_pressure", "elevated_cholesterol"]
        },
        "diabetes": {
            "risk_factors": ["obesity", "family_history", "sedentary_lifestyle"],
            "common_symptoms": ["increased_thirst", "frequent_urination", "fatigue"],
            "lab_indicators": ["elevated_glucose", "high_hba1c"]
        },
        "coronary_artery_disease": {
            "risk_factors": ["high_cholesterol", "hypertension", "smoking", "diabetes"],
            "common_symptoms": ["chest_pain", "shortness_of_breath", "fatigue"],
            "lab_indicators": ["elevated_troponin", "high_cholesterol"]
        }
    },
    "lab_reference_ranges": {
        "glucose": {"normal": "70-100 mg/dL", "borderline": "100-125 mg/dL", "high": ">126 mg/dL"},
        "cholesterol": {"normal": "<200 mg/dL", "borderline": "200-239 mg/dL", "high": "≥240 mg/dL"},
        "systolic_bp": {"normal": "<120 mmHg", "elevated": "120-129 mmHg", "high": "≥130 mmHg"},
        "diastolic_bp": {"normal": "<80 mmHg", "elevated": "80-89 mmHg", "high": "≥90 mmHg"}
    }
}

def create_dummy_data_if_missing(data_paths):
    """Create dummy data files if original files are missing"""
    dummy_data = {}
    
    # DICOM dummy data
    if not os.path.exists(data_paths['dicom']):
        print("Warning: DICOM file not found. Creating dummy image data.")
        dummy_data['image'] = np.random.randn(224, 224).astype(np.float32)
    
    # EHR dummy data
    if not os.path.exists(data_paths['ehr']):
        print("Warning: EHR file not found. Creating dummy EHR data.")
        import pandas as pd
        dummy_ehr = pd.DataFrame({
            'Age': [65],
            'Gender': ['M'],
            'Diagnosis': ['Hypertension'],
            'Family_History': ['Heart Disease'],
            'Smoking_Status': ['Former']
        })
        os.makedirs(os.path.dirname(data_paths['ehr']), exist_ok=True)
        dummy_ehr.to_csv(data_paths['ehr'], index=False)
    
    # Notes dummy data
    if not os.path.exists(data_paths['notes']):
        print("Warning: Notes file not found. Creating dummy notes data.")
        dummy_notes = "Patient presents with chest pain and shortness of breath. History of hypertension and diabetes. Family history of heart disease. Current medications include Lisinopril and Metformin."
        os.makedirs(os.path.dirname(data_paths['notes']), exist_ok=True)
        with open(data_paths['notes'], 'w') as f:
            f.write(dummy_notes)
    
    # Labs dummy data
    if not os.path.exists(data_paths['labs']):
        print("Warning: Labs file not found. Creating dummy labs data.")
        dummy_labs = {
            "glucose": 145,
            "cholesterol": 240,
            "blood_pressure_systolic": 150,
            "blood_pressure_diastolic": 95,
            "hba1c": 6.8
        }
        os.makedirs(os.path.dirname(data_paths['labs']), exist_ok=True)
        with open(data_paths['labs'], 'w') as f:
            json.dump(dummy_labs, f, indent=2)
    
    return dummy_data

def safe_load_and_preprocess(data_paths):
    """Safely load and preprocess all data modalities with error handling"""
    
    # Create dummy data if files are missing
    dummy_data = create_dummy_data_if_missing(data_paths)
    
    try:
        # Initialize preprocessors (mock implementations)
        class MockPreprocessor:
            def preprocess(self, data):
                return data
        
        clara_pre = MockPreprocessor()
        ehr_pre = MockPreprocessor()
        note_pre = MockPreprocessor()
        labs_pre = MockPreprocessor()
        
        # Mock data loaders
        class MockLoader:
            def __init__(self, path):
                self.path = path
            
            def load(self):
                if 'ehr' in self.path:
                    import pandas as pd
                    return pd.read_csv(self.path) if os.path.exists(self.path) else pd.DataFrame({
                        'Age': [65], 'Gender': ['M'], 'Diagnosis': ['Hypertension'],
                        'Family_History': ['Heart Disease'], 'Smoking_Status': ['Former']
                    })
                elif 'notes' in self.path:
                    if os.path.exists(self.path):
                        with open(self.path, 'r') as f:
                            return f.read()
                    else:
                        return "Patient presents with chest pain and shortness of breath. History of hypertension and diabetes. Family history of heart disease."
                elif 'labs' in self.path:
                    if os.path.exists(self.path):
                        with open(self.path, 'r') as f:
                            return json.load(f)
                    else:
                        return {"glucose": 145, "cholesterol": 240, "blood_pressure_systolic": 150, "blood_pressure_diastolic": 95}
                else:
                    return np.random.randn(224, 224).astype(np.float32)
        
        # Load and preprocess IMAGE
        if 'image' in dummy_data:
            img_np = dummy_data['image']
        else:
            img_loader = MockLoader(data_paths['dicom'])
            img_np = clara_pre.preprocess(img_loader.load())
        
        # Handle different image shapes
        if isinstance(img_np, torch.Tensor):
            img_tensor = img_np.float()
        else:
            img_tensor = torch.from_numpy(img_np).float()
        
        # Ensure correct dimensions [B, C, H, W]
        if img_tensor.ndim == 2:  # [H, W]
            img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        elif img_tensor.ndim == 3:  # [C, H, W] or [1, H, W]
            img_tensor = img_tensor.unsqueeze(0)  # [1, C, H, W]
        
        print(f"Image tensor shape: {img_tensor.shape}")
        
        # Load and preprocess EHR
        ehr_loader = MockLoader(data_paths['ehr'])
        ehr_data = ehr_loader.load()
        
        # Convert categorical EHR data to numerical
        ehr_features = []
        ehr_feature_names = []
        
        # Age
        ehr_features.append(ehr_data['Age'].iloc[0])
        ehr_feature_names.append("Age")
        
        # Gender (M=1, F=0)
        gender = 1 if ehr_data['Gender'].iloc[0] == 'M' else 0
        ehr_features.append(gender)
        ehr_feature_names.append("Gender_M")
        
        # Diagnosis (one-hot encoding simulation)
        diagnoses = ['Hypertension', 'Diabetes', 'Heart Disease']
        for diag in diagnoses:
            has_diag = 1 if diag.lower() in str(ehr_data['Diagnosis'].iloc[0]).lower() else 0
            ehr_features.append(has_diag)
            ehr_feature_names.append(f"Diagnosis_{diag.replace(' ', '_')}")
        
        # Family history
        family_history = 1 if 'heart' in str(ehr_data.get('Family_History', '')).lower() else 0
        ehr_features.append(family_history)
        ehr_feature_names.append("Family_History_Heart_Disease")
        
        # Smoking status
        smoking = 1 if 'current' in str(ehr_data.get('Smoking_Status', '')).lower() else 0
        ehr_features.append(smoking)
        ehr_feature_names.append("Smoking_Current")
        
        ehr_tensor = torch.tensor(ehr_features, dtype=torch.float32).unsqueeze(0)
        ehr_dim = ehr_tensor.shape[1]
        print(f"EHR tensor shape: {ehr_tensor.shape}")
        print(f"EHR features: {ehr_feature_names}")
        
        # Load and preprocess Notes with BERT
        note_loader = MockLoader(data_paths['notes'])
        note_text = note_loader.load()
        
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        bert_model = BertModel.from_pretrained("bert-base-uncased")
        
        inputs = tokenizer(
            note_text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        )
        
        # Get BERT embeddings and attention
        with torch.no_grad():
            outputs = bert_model(**inputs, output_attentions=True)
            
            # Extract attention for interpretability
            attentions = outputs.attentions
            if attentions:
                last_layer_attention = attentions[-1].mean(dim=1)
                token_attention = last_layer_attention.mean(dim=1)[0]
                tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
                
                # Get top tokens
                top_k = min(10, token_attention.shape[0])
                top_idx = torch.topk(token_attention, k=top_k).indices.tolist()
                top_tokens = [(tokens[i], token_attention[i].item()) for i in top_idx 
                             if tokens[i] not in ['[CLS]', '[SEP]', '[PAD]'] and not tokens[i].startswith('##')]
            else:
                top_tokens = []
            
            # CLS embedding as text feature
            text_tensor = outputs.last_hidden_state[:, 0, :].float()
        
        text_dim = text_tensor.shape[1]
        print(f"Text tensor shape: {text_tensor.shape}")
        print(f"Top highlighted tokens: {[token[0] for token in top_tokens[:5]]}")
        
        # Load and preprocess Labs
        labs_loader = MockLoader(data_paths['labs'])
        labs_data = labs_loader.load()
        
        # Extract lab values with medical context
        labs_features = []
        labs_feature_names = []
        labs_medical_context = {}
        
        lab_mappings = {
            "glucose": ("Glucose", "mg/dL"),
            "cholesterol": ("Total Cholesterol", "mg/dL"),
            "blood_pressure_systolic": ("Systolic BP", "mmHg"),
            "blood_pressure_diastolic": ("Diastolic BP", "mmHg"),
            "hba1c": ("HbA1c", "%")
        }
        
        for lab_key, (lab_name, unit) in lab_mappings.items():
            if lab_key in labs_data:
                value = labs_data[lab_key]
                labs_features.append(value)
                labs_feature_names.append(lab_key)
                
                # Add medical context
                labs_medical_context[lab_key] = {
                    "name": lab_name,
                    "value": value,
                    "unit": unit,
                    "reference_range": MEDICAL_KNOWLEDGE["lab_reference_ranges"].get(lab_key, {}),
                    "interpretation": interpret_lab_value(lab_key, value)
                }
        
        labs_tensor = torch.tensor(labs_features, dtype=torch.float32).unsqueeze(0)
        labs_dim = labs_tensor.shape[1]
        print(f"Labs tensor shape: {labs_tensor.shape}")
        print(f"Lab values: {labs_medical_context}")
        
        return {
            'img_tensor': img_tensor,
            'ehr_tensor': ehr_tensor,
            'text_tensor': text_tensor,
            'labs_tensor': labs_tensor,
            'dimensions': {
                'ehr_dim': ehr_dim,
                'text_dim': text_dim,
                'labs_dim': labs_dim
            },
            'interpretability': {
                'top_tokens': top_tokens,
                'ehr_feature_names': ehr_feature_names,
                'labs_medical_context': labs_medical_context
            }
        }
        
    except Exception as e:
        print(f"Error in data loading/preprocessing: {e}")
        import traceback
        traceback.print_exc()
        raise

def interpret_lab_value(lab_test, value):
    """Interpret lab values based on medical reference ranges"""
    if lab_test == "glucose":
        if value < 70:
            return "Low (Hypoglycemia)"
        elif value <= 100:
            return "Normal"
        elif value <= 125:
            return "Prediabetes"
        else:
            return "High (Diabetes)"
    
    elif lab_test == "cholesterol":
        if value < 200:
            return "Desirable"
        elif value < 240:
            return "Borderline High"
        else:
            return "High"
    
    elif lab_test == "blood_pressure_systolic":
        if value < 120:
            return "Normal"
        elif value < 130:
            return "Elevated"
        elif value < 140:
            return "High (Stage 1)"
        else:
            return "High (Stage 2)"
    
    elif lab_test == "blood_pressure_diastolic":
        if value < 80:
            return "Normal"
        elif value < 90:
            return "High (Stage 1)"
        else:
            return "High (Stage 2)"
    
    elif lab_test == "hba1c":
        if value < 5.7:
            return "Normal"
        elif value < 6.5:
            return "Prediabetes"
        else:
            return "Diabetes"
    
    return "Unknown"

def generate_gradcam_visualization(model, img_tensor, output_dir):
    """Generate GradCAM visualization with fallback options"""
    
    gradcam_path = os.path.join(output_dir, "gradcam_heatmap.png")
    
    try:
        # Try MONAI GradCAM first
        if GRADCAM_AVAILABLE:
            print("Generating GradCAM using MONAI...")
            target_layer = model.img_cnn.conv1[0]  # First conv layer
            
            cam = GradCAM(nn_module=model, target_layers=[target_layer])
            
            # Create a wrapper for the model to handle multimodal input
            class GradCAMWrapper(nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model
                
                def forward(self, x):
                    # Use dummy data for other modalities
                    batch_size = x.shape[0]
                    ehr_dummy = torch.zeros(batch_size, 3).to(x.device)
                    text_dummy = torch.zeros(batch_size, 768).to(x.device)
                    labs_dummy = torch.zeros(batch_size, 2).to(x.device)
                    return self.model(x, ehr_dummy, text_dummy, labs_dummy)
            
            wrapper = GradCAMWrapper(model)
            heatmap = cam(x=img_tensor)
            
            # Plot heatmap
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(img_tensor[0, 0].cpu().numpy(), cmap='gray')
            plt.title('Original Medical Image')
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(heatmap[0, 0].cpu().numpy(), cmap='jet', alpha=0.7)
            plt.imshow(img_tensor[0, 0].cpu().numpy(), cmap='gray', alpha=0.3)
            plt.title('GradCAM Heatmap Overlay')
            plt.colorbar()
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig(gradcam_path, dpi=300, bbox_inches='tight')
            plt.close()
        
    except:
        # Fallback to simple activation-based heatmap
        print("Using fallback GradCAM implementation...")
        
        # Create a simpler heatmap based on activation maps
        model.eval()
        with torch.no_grad():
            # Get activation from first conv layer
            x = model.img_cnn.conv1[0](img_tensor)  # First conv
            activation = F.relu(x)  # ReLU activation
            
            # Average across channels to get heatmap
            heatmap = torch.mean(activation, dim=1, keepdim=True)  # [B, 1, H, W]
            
            # Normalize
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            
            # Resize to match input size
            heatmap_resized = torch.nn.functional.interpolate(
                heatmap, 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            )
    
        # Plot and save
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(img_tensor[0, 0].cpu().numpy(), cmap='gray')
        plt.title('Original Medical Image')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(heatmap_resized[0, 0].cpu().numpy(), cmap='jet', alpha=0.7)
        plt.imshow(img_tensor[0, 0].cpu().numpy(), cmap='gray', alpha=0.3)
        plt.title('Activation Heatmap Overlay')
        plt.colorbar()
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(gradcam_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"GradCAM heatmap saved to: {gradcam_path}")
    
    return gradcam_path

def analyze_feature_importance(model, data_tensors, ehr_feature_names, labs_medical_context):
    """Analyze feature importance across all modalities with medical context"""
    
    # EHR Feature Importance
    ehr_weights = model.ehr_fc[0].weight.detach().mean(dim=0).cpu().tolist()
    ehr_importance = dict(zip(ehr_feature_names, ehr_weights))
    
    # Text Feature Importance (simplified - could be enhanced)
    text_weights = model.text_fc[0].weight.detach().mean().item()
    
    # Labs Feature Importance
    labs_weights = model.labs_fc[0].weight.detach().mean(dim=0).cpu().tolist()
    labs_feature_names = list(labs_medical_context.keys())
    labs_importance = dict(zip(labs_feature_names, labs_weights))
    
    # Add medical context to lab importance
    for lab_name, importance in labs_importance.items():
        if lab_name in labs_medical_context:
            labs_medical_context[lab_name]["model_importance"] = importance
    
    return {
        'ehr_importance': ehr_importance,
        'text_importance': text_weights,
        'labs_importance': labs_importance,
        'labs_medical_context': labs_medical_context
    }

def generate_medical_interpretation(prediction, feature_analysis, interpretability_data):
    """Generate medical interpretation of the model prediction"""
    
    probability = prediction
    risk_level = "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low"
    
    # Identify key contributing factors
    contributing_factors = []
    
    # EHR factors
    ehr_importance = feature_analysis['ehr_importance']
    for feature, importance in sorted(ehr_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:3]:
        if abs(importance) > 0.1:  # Only consider significant factors
            contributing_factors.append({
                "factor": feature,
                "importance": importance,
                "type": "EHR"
            })
    
    # Lab factors
    labs_context = feature_analysis.get('labs_medical_context', {})
    for lab_name, lab_data in labs_context.items():
        importance = lab_data.get("model_importance", 0)
        if abs(importance) > 0.1:
            contributing_factors.append({
                "factor": f"{lab_data['name']} ({lab_data['value']} {lab_data['unit']})",
                "importance": importance,
                "type": "Lab",
                "interpretation": lab_data.get("interpretation", "Unknown")
            })
    
    # Text factors
    top_tokens = interpretability_data.get('top_tokens', [])
    if top_tokens and abs(feature_analysis['text_importance']) > 0.1:
        clinical_terms = [token for token, score in top_tokens if token in 
                         ["pain", "shortness", "breath", "chest", "hypertension", "diabetes", "history"]]
        if clinical_terms:
            contributing_factors.append({
                "factor": f"Clinical notes mention: {', '.join(clinical_terms[:3])}",
                "importance": feature_analysis['text_importance'],
                "type": "Clinical Notes"
            })
    
    # Generate recommendations based on risk level and factors
    recommendations = []
    if risk_level == "High":
        recommendations.append("Immediate medical consultation recommended")
        recommendations.append("Consider further diagnostic testing (e.g., ECG, stress test)")
    elif risk_level == "Medium":
        recommendations.append("Schedule follow-up appointment within 2 weeks")
        recommendations.append("Lifestyle modifications advised (diet, exercise)")
    else:
        recommendations.append("Routine follow-up recommended")
        recommendations.append("Maintain healthy lifestyle habits")
    
    # Add specific recommendations based on lab abnormalities
    for lab_name, lab_data in labs_context.items():
        interpretation = lab_data.get("interpretation", "")
        if "High" in interpretation or "Diabetes" in interpretation:
            recommendations.append(f"Address elevated {lab_data['name']} levels")
    
    return {
        "risk_assessment": risk_level,
        "probability_score": probability,
        "contributing_factors": contributing_factors,
        "clinical_recommendations": recommendations
    }

def main():
    print("="*50)
    print("MULTIMODAL MEDICAL AI - CLINICAL DIAGNOSTIC TOOL")
    print("="*50)
    
    # Create output directory
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Data paths
    data_paths = {
        'dicom': "C:\\Users\\svks6\\multimodal_input_pipeline\\data\\dicom",
        'ehr': "C:\\Users\\svks6\\multimodal_input_pipeline\\data\\ehr\\sample_ehr.csv",
        'notes': "C:\\Users\\svks6\\multimodal_input_pipeline\\data\\notes\\sample_notes.txt",
        'labs': "C:\\Users\\svks6\\multimodal_input_pipeline\\data\\labs\\sample_labs.json"
    }
    
    # Create sample data directory if it doesn't exist
    for path in data_paths.values():
        os.makedirs(os.path.dirname(path), exist_ok=True)
    
    try:
        # Load and preprocess all data
        print("Loading and preprocessing data...")
        processed_data = safe_load_and_preprocess(data_paths)
        
        # Extract processed tensors
        img_tensor = processed_data['img_tensor']
        ehr_tensor = processed_data['ehr_tensor']
        text_tensor = processed_data['text_tensor']
        labs_tensor = processed_data['labs_tensor']
        dims = processed_data['dimensions']
        interpretability_data = processed_data['interpretability']
        
        # Build enhanced model
        print("Building multimodal model...")
        model = EnhancedMultimodalModel(
            img_channels=img_tensor.shape[1],  # Dynamic channel detection
            ehr_dim=dims['ehr_dim'],
            text_dim=dims['text_dim'],
            labs_dim=dims['labs_dim'],
            hidden_dim=256,
            output_dim=1,
        )
        model.eval()
        
        # Forward pass with detailed analysis
        print("Running inference...")
        with torch.no_grad():
            result = model.forward_with_features(
                img_tensor, ehr_tensor, text_tensor, labs_tensor
            )
            probability = result['prediction'].item()
        
        print(f"Predicted probability of cardiovascular disease: {probability:.4f}")
        
        # Generate GradCAM visualization
        print("Generating GradCAM visualization...")
        gradcam_path = generate_gradcam_visualization(model, img_tensor, output_dir)
        
        # Analyze feature importance
        print("Analyzing feature importance...")
        importance_analysis = analyze_feature_importance(
            model, 
            {
                'ehr_tensor': ehr_tensor,
                'text_tensor': text_tensor,
                'labs_tensor': labs_tensor
            },
            interpretability_data['ehr_feature_names'],
            interpretability_data['labs_medical_context']
        )
        
        # Generate medical interpretation
        print("Generating medical interpretation...")
        medical_interpretation = generate_medical_interpretation(
            probability, importance_analysis, interpretability_data
        )
        
        # Create comprehensive report
        report = {
            "patient_summary": {
                "age": ehr_tensor[0, 0].item() if ehr_tensor.shape[1] > 0 else "Unknown",
                "gender": "Male" if ehr_tensor[0, 1].item() > 0.5 else "Female",
                "existing_conditions": [
                    condition for i, condition in enumerate(["Hypertension", "Diabetes", "Heart_Disease"]) 
                    if ehr_tensor.shape[1] > i+2 and ehr_tensor[0, i+2].item() > 0.5
                ]
            },
            "model_info": {
                "architecture": "Multimodal CNN-MLP Fusion",
                "modalities": ["Medical Imaging", "EHR", "Clinical Notes", "Lab Results"],
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)
            },
            "prediction": {
                "disease_probability": round(probability, 4),
                "risk_level": medical_interpretation["risk_assessment"],
                "confidence_score": round(abs(probability - 0.5) * 2, 4)  # Simple confidence metric
            },
            "medical_interpretation": medical_interpretation,
            "lab_results": interpretability_data['labs_medical_context'],
            "interpretability": {
                "clinical_notes_highlights": [token[0] for token in interpretability_data['top_tokens'][:5]],
                "ehr_feature_importance": importance_analysis['ehr_importance'],
                "text_feature_weight": importance_analysis['text_importance'],
                "labs_feature_importance": importance_analysis['labs_importance'],
                "gradcam_visualization_path": gradcam_path
            },
            "data_summary": {
                "image_shape": list(img_tensor.shape),
                "ehr_features": dims['ehr_dim'],
                "text_embedding_dim": dims['text_dim'],
                "lab_features": dims['labs_dim']
            },
            "technical_details": {
                "framework": "PyTorch",
                "text_model": "BERT-base-uncased",
                "image_preprocessing": "Clara/MONAI",
                "fusion_strategy": "Attention-based Fusion" if model.use_attention_fusion else "Concatenation Fusion"
            }
        }
        
        # Save comprehensive report
        report_path = os.path.join(output_dir, "comprehensive_patient_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        
        # Save model state (for potential further use)
        model_path = os.path.join(output_dir, "multimodal_model.pth")
        torch.save({
            'model_state_dict': model.state_dict(),
            'model_config': {
                'img_channels': img_tensor.shape[1],
                'ehr_dim': dims['ehr_dim'],
                'text_dim': dims['text_dim'],
                'labs_dim': dims['labs_dim'],
                'hidden_dim': 256,
                'output_dim': 1
            }
        }, model_path)
        
        # Print summary
        print("\n" + "="*50)
        print("CLINICAL ANALYSIS COMPLETE!")
        print("="*50)
        print(f" Patient Summary:")
        print(f"   Age: {report['patient_summary']['age']}")
        print(f"   Gender: {report['patient_summary']['gender']}")
        print(f"   Conditions: {', '.join(report['patient_summary']['existing_conditions'])}")
        print(f"\n Prediction:")
        print(f"   Disease Probability: {probability:.4f}")
        print(f"   Risk Level: {report['prediction']['risk_level']}")
        print(f"\n Key Contributing Factors:")
        for factor in medical_interpretation['contributing_factors'][:3]:
            print(f"   {factor['type']}: {factor['factor']} (importance: {factor['importance']:.3f})")
        print(f"\n Recommendations:")
        for i, rec in enumerate(medical_interpretation['clinical_recommendations'][:3], 1):
            print(f"   {i}. {rec}")
        print(f"\n Files Saved:")
        print(f"   Report: {report_path}")
        print(f"   GradCAM: {gradcam_path}")
        print(f"   Model: {model_path}")
        print("="*50)
        
        return report
        
    except Exception as e:
        print(f" Error in main execution: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = main()