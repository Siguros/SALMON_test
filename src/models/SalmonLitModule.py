from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy


class SalmonLitModule(LightningModule):
    def __init__(self, backbone, attention1, attention2, attention3, args):
        super().__init__()
        self.save_hyperparameters()

        self.backbone = backbone
        self.attention1 = attention1
        self.attention2 = attention2
        self.attention3 = attention3
        self.args = args

        self.criterion = torch.nn.CrossEntropyLoss()
        self.train_acc = Accuracy()
        self.train_loss = MeanMetric()

    def forward(self, x):
        out_backbone, _, x1, x2, x3 = self.backbone(x)
        out1, _ = self.attention1(x1)
        out2, _ = self.attention2(x2)
        out3, _ = self.attention3(x3)
        return out1, out2, out3, out_backbone

    def model_step(self, batch):
        inputs, labels = batch
        out1, out2, out3, out_backbone = self(inputs)
        return out1, out2, out3, out_backbone, labels

    def training_step(self, batch, batch_idx):
        out1, out2, out3, out_backbone, labels = self.model_step(batch)

        loss = self.criterion(out_backbone, labels)
        for output in [out1, out2, out3]:
            loss += self.criterion(output, labels)
            loss += self.cross_entropy_distillation(output, out_backbone.detach())

        self.train_acc(torch.argmax(out_backbone, dim=1), labels)
        self.train_loss(loss)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def cross_entropy_distillation(self, student_output, teacher_output):
        log_softmax_outputs = F.log_softmax(student_output / self.args.temperature, dim=1)
        softmax_targets = F.softmax(teacher_output / self.args.temperature, dim=1)
        return -(log_softmax_outputs * softmax_targets).sum(dim=1).mean()

    # Validation step, test step, configure optimizers, etc.


    def validation_step(self, batch, batch_idx):
        images, labels = batch
        out1, out2, out3, out_backbone = self(images)

        loss = self.criterion(out_backbone, labels)
        preds = torch.argmax(out_backbone, dim=1)
        acc = self.val_acc(preds, labels)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", acc, on_step=False, on_epoch=True)

        return {"val_loss": loss, "val_acc": acc}

    def on_validation_epoch_end(self):
        acc = self.val_acc.compute()
        self.val_acc_best.update(acc)
        self.log("val/acc_best", self.val_acc_best.compute(), prog_bar=True)
        self.val_acc.reset()

    def test_step(self, batch, batch_idx):
        images, labels = batch
        out1, out2, out3, out_backbone = self(images)

        loss = self.criterion(out_backbone, labels)
        preds = torch.argmax(out_backbone, dim=1)
        acc = self.test_acc(preds, labels)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", acc, on_step=False, on_epoch=True)

        return {"test_loss": loss, "test_acc": acc}

    def on_test_epoch_end(self):
        # 여기서 필요한 추가적인 작업을 수행할 수 있습니다.
        pass

    def setup(self, stage: str) -> None:
        """모델의 초기화 및 설정을 위한 메서드."""
        # 여기서 필요한 초기화 또는 설정을 수행합니다.
        # 예를 들어, 모델의 가중치를 불러오거나, 특정 조건에 따라 모델 구성을 변경할 수 있습니다.
        if stage == "fit":
            pass
            #  self.net = torch.compile(self.net)
            # 훈련 단계에서만 특정 작업을 수행합니다.
            # 예: self.backbone = self.load_pretrained_backbone()
            
    def configure_optimizers(self) -> Dict[str, Any]:
        """모델 최적화를 위한 옵티마이저 및 학습률 스케줄러 설정."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.args.step_size, gamma=self.args.gamma)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }



if __name__ == "__main__":
    _ = SalmonLitModule(None, None, None, None)
