from collections import OrderedDict
import torch
from ultralytics.models.yolo.detect import DetectionTrainer

def add_classification_dropout(model, p):
    if not 0 <= p < 1:
        raise ValueError("Invalid dropout probability")
    head = model.model[-1]
    if not hasattr(head, "cv3") or getattr(head, "end2end", False):
        raise ValueError("Expected standard YOLO detection head")
    for i, branch in enumerate(head.cv3):
        if "feature_dropout" in branch._modules:
            if branch.feature_dropout.p != p:
                raise ValueError("Dropout mismatch")
            continue
        head.cv3[i] = torch.nn.Sequential(OrderedDict(
            [("feature_dropout", torch.nn.Dropout2d(p)), *branch.named_children()]
        ))
    return model

def dropout_trainer(p):
    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            return add_classification_dropout(model, p)
        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)
    return Trainer
