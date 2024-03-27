from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy
from src.models.components.exp2_model import IntegratedResNet
from aihwkit.optim import AnalogSGD, AnalogAdam
from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.presets import TikiTakaEcRamPreset, IdealizedPreset, EcRamPreset
from aihwkit.simulator.configs import MappingParameter
from aihwkit.simulator.rpu_base import cuda
from aihwkit.simulator.presets import GokmenVlasovPreset
from aihwkit.simulator.configs import (
    InferenceRPUConfig,
    UnitCellRPUConfig,
    SingleRPUConfig,
    BufferedTransferCompound,
    SoftBoundsDevice,
    ConstantStepDevice,
    MappingParameter,
    IOParameters,
    UpdateParameters,IdealDevice
)
from aihwkit.simulator.configs import SoftBoundsPmaxDevice
from aihwkit.simulator.configs import SingleRPUConfig
from aihwkit.simulator.configs  import SoftBoundsDevice, SoftBoundsPmaxDevice
import hydra

class SalmonLitModule(LightningModule):
    def __init__(
        self,
        model: str,
        integrated_resnet: IntegratedResNet,
        optimizer: dict,
        scheduler: dict,
        compile: bool,
        dataset: str,
        epoch: int,
        dataset_path: str,
        autoaugment: bool,
        batchsize: int,
        N_CLASSES: int
    ):
        super().__init__()
        self.save_hyperparameters()

        # Initialize only the backbone component from the integrated_resnet
        self.backbone = integrated_resnet.backbone

        # Store additional parameters as needed
        self.compile = compile

        # Optimizer and scheduler settings
        self.optimizer_config = optimizer
        self.scheduler_config = scheduler

        # Initialize metrics
        self.criterion = torch.nn.CrossEntropyLoss()
        self.train_acc = Accuracy(task="multiclass", num_classes=N_CLASSES)
        self.val_acc = Accuracy(task="multiclass", num_classes=N_CLASSES)
        self.test_acc = Accuracy(task="multiclass", num_classes=N_CLASSES)
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.val_acc_best = MaxMetric()
        
    def forward(self, x):
        # Forward pass through the backbone only
        return self.backbone(x)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)  # Directly use outputs from the backbone
        loss = self.criterion(outputs, labels)

        self.train_acc(torch.argmax(outputs, dim=1), labels)
        self.train_loss(loss)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        acc = self.val_acc(torch.argmax(outputs, dim=1), labels)

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", acc, on_step=False, on_epoch=True)
        return {"val_loss": loss, "val_acc": acc}

    def test_step(self, batch, batch_idx):
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        acc = self.test_acc(torch.argmax(outputs, dim=1), labels)

        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", acc, on_step=False, on_epoch=True)
        return {"test_loss": loss, "test_acc": acc}

    def configure_optimizers(self):
    # 최적화기 인스턴스화
        optimizer = hydra.utils.instantiate(self.hparams.optimizer, params=self.parameters())

        # 스케줄러가 구성에 포함되어 있는 경우 인스턴스화
        if 'scheduler' in self.hparams:
            scheduler = hydra.utils.instantiate(self.hparams.scheduler, optimizer=optimizer)
            scheduler_config = {
                "scheduler": scheduler,
                "monitor": "val/loss",  # 학습률 스케줄러가 참조할 성능 지표
                "interval": "epoch",  # 스케줄러의 갱신 간격 ('epoch' 또는 'step')
                "frequency": 1,  # 갱신 빈도
            }
            return [optimizer], [scheduler_config]
        
        # 스케줄러가 없는 경우, 최적화기만 반환
        return [optimizer]
