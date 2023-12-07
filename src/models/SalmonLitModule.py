from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy


class SalmonLitModule(LightningModule):
    def __init__(self, backbone, attention1, attention2, attention3, args):
        super().__init__()
        self.save_hyperparameters()

        # 모델 구성요소 설정
        self.backbone = backbone
        self.attention1 = attention1
        self.attention2 = attention2
        self.attention3 = attention3
        self.args = args

        # 손실함수 및 측정 지표
        self.criterion = torch.nn.CrossEntropyLoss()
        self.train_acc = Accuracy()
        self.val_acc = Accuracy()
        self.test_acc = Accuracy()
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_acc_best = MaxMetric()

    def forward(self, x):
        # 모델의 forward 로직 구현
        # 백본 네트워크와 주목 층을 통과시킨 결과 반환
        out_backbone, _, x1, x2, x3 = self.backbone(x)
        out1, _ = self.attention1(x1)
        out2, _ = self.attention2(x2)
        out3, _ = self.attention3(x3)
        return out1, out2, out3, out_backbone

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        out1, out2, out3, out_backbone = self(inputs)
        
        # 여러 출력을 기반으로 손실 계산
        loss = self.criterion(out_backbone, labels)
        for output in [out1, out2, out3]:
            loss += self.criterion(output, labels)

        # 정확도 계산
        preds = torch.argmax(out_backbone, dim=1)
        self.train_acc(preds, labels)
        self.train_loss(loss)

        # 로그 기록
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True)
        return loss


    def on_train_epoch_end(self) -> None:
        "Lightning hook that is called when a training epoch ends."
        pass

    def validation_step(self, batch, batch_idx):
    images, labels = batch
    out_backbone, _, x1, x2, x3 = self.backbone(images)
    out_attention1, _ = self.attention1(x1)
    out_attention2, _ = self.attention2(x2)
    out_attention3, _ = self.attention3(x3)

    outputs = [out_backbone, out_attention3, out_attention2, out_attention1]
    ensemble = sum(outputs) / len(outputs)
    outputs.append(ensemble)

    for classifier_index, output in enumerate(outputs):
        preds = torch.argmax(output, dim=1)
        acc = self.val_acc(preds, labels)
        self.log(f'val/acc_{classifier_index}', acc, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        images, labels = batch
        # 같은 방식으로 out_backbone, out_attention1, out_attention2, out_attention3를 계산
        # outputs 및 ensemble을 계산
        # for loop를 사용하여 각 출력에 대한 정확도를 계산하고 로그에 기록


    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        acc = self.val_acc.compute()  # get current val acc
        self.val_acc_best(acc)  # update best so far val acc
        # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log("val/acc_best", self.val_acc_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)

        # update and log metrics
        self.test_loss(loss)
        self.test_acc(preds, targets)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


if __name__ == "__main__":
    _ = SalmonLitModule(None, None, None, None)
