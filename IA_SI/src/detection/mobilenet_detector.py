import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from functools import partial

class DropoutClassificationHead(SSDLiteClassificationHead):
    def __init__(self, channels, anchors, num_classes, norm_layer, dropout):
        super().__init__(channels, anchors, num_classes, norm_layer)
        self.feature_dropout = torch.nn.Dropout2d(dropout)

    def forward(self, x):
        return super().forward([self.feature_dropout(f) for f in x])

def build_model(pretrained=True, dropout=0.0):
    if not 0 <= dropout < 1:
        raise ValueError("Invalid dropout probability")
    model=ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None,weights_backbone=None,trainable_backbone_layers=6 if pretrained else None,score_thresh=0.001,detections_per_img=100)
    channels=[block[0][0].in_channels for block in model.head.classification_head.module_list]
    anchors=model.anchor_generator.num_anchors_per_location()
    model.head.classification_head=SSDLiteClassificationHead(channels,anchors,3,partial(torch.nn.BatchNorm2d,eps=0.001,momentum=0.03))
    if dropout:
        model.head.classification_head = DropoutClassificationHead(channels,anchors,3,partial(torch.nn.BatchNorm2d,eps=0.001,momentum=0.03),dropout)
    return model
