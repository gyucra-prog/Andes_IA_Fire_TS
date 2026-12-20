import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead
from functools import partial

def build_model(pretrained=True):
    model=ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None,weights_backbone=None,trainable_backbone_layers=6 if pretrained else None,score_thresh=0.001,detections_per_img=100)
    channels=[block[0][0].in_channels for block in model.head.classification_head.module_list]
    anchors=model.anchor_generator.num_anchors_per_location()
    model.head.classification_head=SSDLiteClassificationHead(channels,anchors,3,partial(torch.nn.BatchNorm2d,eps=0.001,momentum=0.03))
    return model
