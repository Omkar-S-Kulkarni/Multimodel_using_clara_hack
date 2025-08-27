import torch
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd, ResizeWithPadOrCropd
from monai.networks.nets import densenet121

class ClaraImagingPreprocessor:
    def __init__(self, target_size=(224,224)):
        self.target_size = target_size
        self.transforms = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            ScaleIntensityd(keys=["image"]),
            ResizeWithPadOrCropd(keys=["image"], spatial_size=self.target_size)
        ])
        # Pretrained DenseNet from MONAI (binary classification)
        self.model = densenet121(spatial_dims=2, in_channels=1, out_channels=2)
        self.model.eval()  # inference mode

    def preprocess(self, dicom_series):
        """
        dicom_series: dictionary {"image": path_to_dicom} or similar
        Returns feature vector from DenseNet penultimate layer
        """
        # Apply transforms
        transformed = self.transforms(dicom_series)
        img_tensor = transformed['image'].unsqueeze(0).float()  # shape [1,1,H,W]

        # Pass through DenseNet up to penultimate layer
        with torch.no_grad():
            features = self.model.features(img_tensor)  # shape [1,1024,7,7]
            features = torch.flatten(features, 1)       # flatten to [1, 1024*7*7]

        return features