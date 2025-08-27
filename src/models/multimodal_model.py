import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AttentionFusion(nn.Module):
    """Attention-based fusion mechanism for better performance"""
    def __init__(self, input_dims, hidden_dim=256):
        super().__init__()
        self.input_dims = input_dims
        total_dim = sum(input_dims)
        
        # Attention weights for each modality
        self.attention_weights = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()
            ) for dim in input_dims
        ])
        
        # Feature transformation
        self.feature_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ) for dim in input_dims
        ])
        
        # Final fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * len(input_dims), hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
    
    def forward(self, features_list):
        # Transform features
        transformed_features = []
        attention_weights = []
        
        for i, features in enumerate(features_list):
            # Transform features
            transformed = self.feature_transforms[i](features)
            transformed_features.append(transformed)
            
            # Calculate attention weights
            attention = self.attention_weights[i](features)
            attention_weights.append(attention)
        
        # Apply attention weights
        attended_features = []
        for i, (features, attention) in enumerate(zip(transformed_features, attention_weights)):
            attended = features * attention
            attended_features.append(attended)
        
        # Concatenate and fuse
        fused = torch.cat(attended_features, dim=1)
        output = self.fusion_layer(fused)
        
        return output, attention_weights

class EnhancedCNN(nn.Module):
    """Enhanced CNN with residual connections and attention"""
    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, stride=2, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # Residual blocks
        self.res_block1 = self._make_res_block(base_channels, base_channels * 2, stride=2)
        self.res_block2 = self._make_res_block(base_channels * 2, base_channels * 4, stride=2)
        self.res_block3 = self._make_res_block(base_channels * 4, base_channels * 8, stride=2)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature dimension
        self.feature_dim = base_channels * 8
    
    def _make_res_block(self, in_channels, out_channels, stride=1):
        layers = []
        
        # Main path
        layers.extend([
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # Initial conv
        x = self.conv1(x)
        
        # Residual blocks
        residual = x
        x = self.res_block1(x)
        if x.shape != residual.shape:
            residual = F.adaptive_avg_pool2d(residual, x.shape[-2:])
            if residual.shape[1] != x.shape[1]:
                residual = F.pad(residual, [0, 0, 0, 0, 0, x.shape[1] - residual.shape[1]])
        x = x + residual
        
        residual = x
        x = self.res_block2(x)
        if x.shape != residual.shape:
            residual = F.adaptive_avg_pool2d(residual, x.shape[-2:])
            if residual.shape[1] != x.shape[1]:
                residual = F.pad(residual, [0, 0, 0, 0, 0, x.shape[1] - residual.shape[1]])
        x = x + residual
        
        residual = x
        x = self.res_block3(x)
        if x.shape != residual.shape:
            residual = F.adaptive_avg_pool2d(residual, x.shape[-2:])
            if residual.shape[1] != x.shape[1]:
                residual = F.pad(residual, [0, 0, 0, 0, 0, x.shape[1] - residual.shape[1]])
        x = x + residual
        
        # Global pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        return x

class MultimodalModel(nn.Module):
    """
    Enhanced Multimodal Model with attention fusion and improved architecture
    """
    def __init__(self, img_channels: int, ehr_dim: int, text_dim: int, labs_dim: int,
                 hidden_dim: int = 256, output_dim: int = 1, use_attention_fusion: bool = True):
        super().__init__()
        
        self.use_attention_fusion = use_attention_fusion
        self.hidden_dim = hidden_dim
        
        # ---- Enhanced Image branch (CNN with residual connections) ----
        self.img_cnn = EnhancedCNN(in_channels=img_channels, base_channels=32)
        img_feature_dim = self.img_cnn.feature_dim
        
        self.img_flatten = nn.Flatten()
        self.img_fc = nn.Sequential(
            nn.Linear(img_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # ---- Enhanced EHR branch ----
        self.ehr_fc = nn.Sequential(
            nn.Linear(ehr_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True))

        # ---- Enhanced Text branch ----
        self.text_fc = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # ---- Enhanced Labs branch ----
        self.labs_fc = nn.Sequential(
            nn.Linear(labs_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Fusion layers
        if self.use_attention_fusion:
            self.attention_fusion = AttentionFusion(
                input_dims=[hidden_dim, hidden_dim, hidden_dim, hidden_dim],
                hidden_dim=hidden_dim
            )
            self.fusion_fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        else:
            self.fusion_fc1 = nn.Linear(hidden_dim * 4, hidden_dim // 2)
        
        self.fusion_fc2 = nn.Linear(hidden_dim // 2, output_dim)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, img, ehr, text, labs):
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
        
        return output