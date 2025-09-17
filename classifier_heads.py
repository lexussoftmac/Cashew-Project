import torch.nn as nn


def classifier_head_simple(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, num_classes)
    )

def classifier_head_mlp(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )

def classifier_head_deep(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

def classifier_head_batchnorm(num_features, num_classes):
    return nn.Sequential(
        nn.BatchNorm1d(num_features),
        nn.Dropout(0.5),
        nn.Linear(num_features, num_classes)
    )
    
def classifier_head_leakyrelu(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.LeakyReLU(0.1),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )

def classifier_head_gelu(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 384),
        nn.GELU(),
        nn.Dropout(0.4),
        nn.Linear(384, 128),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes)
    )

def classifier_head_wide(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes)
    )

def classifier_head_narrow(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 64),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(64, num_classes)
    )

def classifier_head_residual(num_features, num_classes):
    class ResidualHead(nn.Module):
        def __init__(self, num_features, num_classes):
            super().__init__()
            self.dropout1 = nn.Dropout(0.5)
            self.fc1 = nn.Linear(num_features, 256)
            self.bn1 = nn.BatchNorm1d(256)
            self.dropout2 = nn.Dropout(0.4)
            self.fc2 = nn.Linear(256, 256)
            self.bn2 = nn.BatchNorm1d(256)
            self.dropout3 = nn.Dropout(0.3)
            self.fc3 = nn.Linear(256, num_classes)
            self.relu = nn.ReLU(inplace=False)
        def forward(self, x):
            x = self.dropout1(x)
            out = self.bn1(self.fc1(x))
            out = self.relu(out)
            residual = out
            out = self.dropout2(out)
            out = self.bn2(self.fc2(out))
            out = self.relu(out)
            out = out + residual
            out = self.dropout3(out)
            out = self.fc3(out)
            return out
    return ResidualHead(num_features, num_classes)

def classifier_head_dropout_only(num_features, num_classes):
    return nn.Sequential(
        nn.Dropout(0.6),
        nn.Linear(num_features, num_classes)
    )

def classifier_head_bn_relu_dropout(num_features, num_classes):
    return nn.Sequential(
        nn.BatchNorm1d(num_features),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(num_features, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, num_classes)
    )

CLASSIFIER_HEADS = [
    classifier_head_simple,
    classifier_head_mlp,
    classifier_head_deep,
    classifier_head_batchnorm,
    classifier_head_leakyrelu,
    classifier_head_gelu,
    classifier_head_wide,
    classifier_head_narrow,
    classifier_head_residual,
    classifier_head_dropout_only,
    classifier_head_bn_relu_dropout
]