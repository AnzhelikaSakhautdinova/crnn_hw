import torch
import torch.nn as nn
import torch.nn.functional as F


class BASE_CRNN(nn.Module):
    """CRNN для распознавания текста."""

    width_stride = 4

    def __init__(self, num_classes, image_height=64, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), nn.AvgPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), nn.AvgPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), nn.AvgPool2d(kernel_size=(2, 1)),
        )
        feature_size = 256 * (image_height // 8)
        self.feature_norm = nn.LayerNorm(feature_size)
        self.projection = nn.Linear(feature_size, 256)
        self.dropout = nn.Dropout(dropout)
        self.sequence_model = nn.LSTM(
            input_size=256, hidden_size=128, num_layers=1,
            bidirectional=True, batch_first=True,
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images):
        features = self.features(images)
        batch_size = features.size(0)
        features = features.permute(0, 3, 1, 2).contiguous()
        features = features.view(batch_size, features.size(1), -1)
        features = self.feature_norm(features)
        features = F.relu(self.projection(features))
        features = self.dropout(features)
        sequence, _ = self.sequence_model(features)
        return self.classifier(sequence).permute(1, 0, 2).contiguous()
