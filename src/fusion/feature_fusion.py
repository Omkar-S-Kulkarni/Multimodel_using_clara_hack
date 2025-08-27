import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from transformers import AutoTokenizer, AutoModel

class FeatureFusion(nn.Module):
    """
    Produces a single fused embedding from:
      - image (np.ndarray HxW or HxWx1, preprocessed to 224x224 range [0,1])
      - ehr_vec (1D np.ndarray)
      - labs_vec (1D np.ndarray)
      - note_text (str)
    """
    def __init__(self, ehr_in_dim: int | None, labs_in_dim: int | None,
                 text_model_name: str = "distilbert-base-uncased"):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ----- Image backbone: ResNet18 → 512-d embedding
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        resnet.fc = nn.Identity()
        self.image_backbone = resnet.to(self.device)
        self.img_out_dim = 512

        # ----- Text backbone: DistilBERT → mean pooled embedding
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        self.text_backbone = AutoModel.from_pretrained(text_model_name).to(self.device)
        self.txt_out_dim = self.text_backbone.config.hidden_size  # 768 for distilbert

        # ----- EHR MLP head → 32-d
        self.ehr_head = None
        self.ehr_out_dim = 0
        if ehr_in_dim and ehr_in_dim > 0:
            self.ehr_head = nn.Sequential(
                nn.Linear(ehr_in_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32)
            ).to(self.device)
            self.ehr_out_dim = 32

        # ----- Labs MLP head → 16-d
        self.labs_head = None
        self.labs_out_dim = 0
        if labs_in_dim and labs_in_dim > 0:
            self.labs_head = nn.Sequential(
                nn.Linear(labs_in_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16)
            ).to(self.device)
            self.labs_out_dim = 16

        self.fused_dim = self.img_out_dim + self.txt_out_dim + self.ehr_out_dim + self.labs_out_dim

    # --------- helpers
    @torch.no_grad()
    def embed_image(self, img_np: np.ndarray) -> torch.Tensor:
        """
        img_np: (H,W) or (H,W,1), already normalized [0,1], ~224x224
        Returns: (512,)
        """
        if img_np.ndim == 2:
            img_np = img_np[..., None]  # (H,W,1)
        # repeat to 3 channels
        img_np = np.repeat(img_np, 3, axis=2)  # (H,W,3)

        # to torch CHW and add batch
        x = torch.from_numpy(img_np.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
        # if not exactly 224x224, interpolate
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)

        feat = self.image_backbone(x)  # (1,512)
        return feat.squeeze(0)  # (512,)

    @torch.no_grad()
    def embed_text(self, text: str) -> torch.Tensor:
        """
        Mean-pool last hidden state. Returns: (hidden_size,)
        """
        toks = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        out = self.text_backbone(**toks)
        last = out.last_hidden_state  # (1, seq, hidden)
        mask = toks["attention_mask"].unsqueeze(-1)  # (1, seq, 1)
        masked = last * mask
        pooled = masked.sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (1, hidden)
        return pooled.squeeze(0)  # (hidden,)

    @torch.no_grad()
    def forward(self,
                img_np: np.ndarray | None,
                ehr_vec: np.ndarray | None,
                labs_vec: np.ndarray | None,
                note_text: str | None) -> torch.Tensor:
        parts = []

        if img_np is not None:
            parts.append(self.embed_image(img_np))

        if note_text is not None and len(note_text.strip()) > 0:
            parts.append(self.embed_text(note_text))

        if ehr_vec is not None and self.ehr_head is not None:
            x = torch.tensor(ehr_vec, dtype=torch.float32, device=self.device).view(1, -1)
            parts.append(self.ehr_head(x).squeeze(0))

        if labs_vec is not None and self.labs_head is not None:
            x = torch.tensor(labs_vec, dtype=torch.float32, device=self.device).view(1, -1)
            parts.append(self.labs_head(x).squeeze(0))

        if not parts:
            raise ValueError("No modalities provided to FeatureFusion")

        fused = torch.cat(parts, dim=-1)  # (fused_dim,)
        return fused  # 1D tensor
