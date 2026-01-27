import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import time
from datetime import datetime, timedelta
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.transforms as T

# --- Rich 库导入 ---
from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TimeElapsedColumn, ProgressColumn
)
from rich.text import Text
from rich.table import Table
from rich import box

import random
import numpy as np

# --- 项目模块导入 ---
from datasets.make_dataloader import make_dataloader, MarketDataset, train_collate_fn
from modeling.baseline import BaselineAMGN
from losses.cross_entropy import CrossEntropyLabelSmooth
from losses.triplet_loss import TripletLoss
from losses.bg_suppression import BackgroundSuppressionLoss
# 【新增】导入 Center Loss
from losses.center_loss import CenterLoss
from utils.metrics import evaluate

# 初始化 Rich Console
console = Console()


# --- 自定义 ETA 列，显示具体的完成时间点 ---
class ETAColumn(ProgressColumn):
    """显示预计完成的具体时间 (例如: ETA 18:30:05)"""

    def render(self, task) -> Text:
        if task.time_remaining is None:
            return Text("-:--:--", style="dim")

        # 当前时间 + 剩余秒数 = 预计完成时间
        completion_time = datetime.now() + timedelta(seconds=task.time_remaining)
        return Text(f"ETA {completion_time.strftime('%H:%M:%S')}", style="cyan")


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


# 定义一个简易的 collate_fn 用于验证集 (返回 img, pid, camid)
def val_collate_fn(batch):
    imgs, pids, camids = zip(*batch)
    return torch.stack(imgs, dim=0), pids, camids


# MarketDatasetEval
class MarketDatasetEval(MarketDataset):
    def __getitem__(self, index):
        img_path, label = self.data[index]
        fname = os.path.basename(img_path)
        pid = int(fname.split('_')[0])
        camid = int(fname.split('_')[1][1])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, pid, camid


class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, max_epochs, warmup_epochs, warmup_factor=0.01, eta_min=1e-6, last_epoch=-1):
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.warmup_factor = warmup_factor
        self.eta_min = eta_min
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / self.warmup_epochs
            factor = self.warmup_factor * (1 - alpha) + alpha
            return [base_lr * factor for base_lr in self.base_lrs]
        else:
            import math
            curr_epoch = self.last_epoch - self.warmup_epochs
            total_epochs = self.max_epochs - self.warmup_epochs
            return [self.eta_min + (base_lr - self.eta_min) *
                    (1 + math.cos(math.pi * curr_epoch / total_epochs)) / 2
                    for base_lr in self.base_lrs]


def main():
    seed_everything(42)

    # 1. 读取配置
    with open('configs/amgn_baseline.yml', 'r') as f:
        cfg = yaml.safe_load(f)
    if not os.path.exists(cfg['OUTPUT_DIR']):
        os.makedirs(cfg['OUTPUT_DIR'])

    # 2. 准备数据
    train_loader, num_classes = make_dataloader(cfg)

    val_transforms = T.Compose([
        T.Resize(cfg['INPUT']['SIZE_TEST']),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    data_root = cfg['DATASETS']['ROOT_DIR']

    num_workers = cfg['DATALOADER']['NUM_WORKERS']

    query_set = MarketDatasetEval(os.path.join(data_root, 'query'),
                                  transform=val_transforms)
    gallery_set = MarketDatasetEval(os.path.join(data_root, 'bounding_box_test'),
                                    transform=val_transforms)

    query_loader = DataLoader(
        query_set,
        batch_size=128,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    gallery_loader = DataLoader(
        gallery_set,
        batch_size=128,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_collate_fn
    )

    console.print(
        f"[bold green]Loaded Datasets:[/bold green] Train {len(train_loader.dataset)}, Query {len(query_set)}, Gallery {len(gallery_set)}")

    # 3. 构建模型
    model = BaselineAMGN(num_classes=num_classes, last_stride=cfg['MODEL']['LAST_STRIDE'])
    model = model.cuda()

    # 4. 优化器 & Loss & Scheduler
    optimizer = optim.Adam(model.parameters(), lr=cfg['SOLVER']['BASE_LR'], weight_decay=cfg['SOLVER']['WEIGHT_DECAY'])

    scheduler = WarmupCosineAnnealingLR(
        optimizer,
        max_epochs=cfg['SOLVER']['MAX_EPOCHS'],
        warmup_epochs=cfg['SOLVER']['WARMUP_EPOCHS'],
        warmup_factor=cfg['SOLVER']['WARMUP_FACTOR'],
        eta_min=1e-6
    )

    scaler = torch.amp.GradScaler('cuda')

    loss_id = CrossEntropyLabelSmooth(num_classes=num_classes).cuda()
    loss_tri = TripletLoss(margin=cfg['SOLVER']['MARGIN']).cuda()
    loss_bg = BackgroundSuppressionLoss(sigma=0.5).cuda()

    # ================= 【新增部分开始】 =================
    # 初始化 Center Loss
    # feat_dim=2048 对应 ResNet50 Global Feature 的维度
    loss_center = CenterLoss(num_classes=num_classes, feat_dim=2048, use_gpu=True)

    # 定义 Center Loss 的专用优化器
    # Center Loss 的参数 (self.centers) 需要单独优化
    # 学习率通常设为 0.5 (比模型学习率大很多)，且不使用 weight_decay
    optimizer_center = optim.SGD(loss_center.parameters(), lr=0.5)
    # ================= 【新增部分结束】 =================

    epochs = cfg['SOLVER']['MAX_EPOCHS']
    eval_interval = 10

    best_map = 0.0
    best_rank1 = 0.0

    # --- 使用自定义的 ETAColumn ---
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=40, complete_style="magenta", finished_style="green"),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        ETAColumn(),
        TextColumn("{task.fields[loss]}"),
    )

    # 5. 训练循环
    with progress:
        overall_task = progress.add_task(
            f"[green]Overall Progress",
            total=epochs,
            loss=""
        )

        for epoch in range(epochs):
            model.train()
            total_loss_meter = 0

            epoch_task = progress.add_task(
                f"Epoch {epoch + 1:03d}/{epochs}",
                total=len(train_loader),
                loss="Loss: 0.0000"
            )

            for i, (images, labels) in enumerate(train_loader):
                images, labels = images.cuda(), labels.cuda()

                # 【修改】清空两个优化器的梯度
                optimizer.zero_grad()
                optimizer_center.zero_grad()

                with torch.amp.autocast('cuda'):
                    (cls_outputs, feats), features_attended = model(images)

                    l_id = loss_id(cls_outputs[0], labels) + loss_id(cls_outputs[1], labels) + loss_id(cls_outputs[2],
                                                                                                       labels)
                    # 使用 Global Feature (feats[0]) 计算 Triplet Loss
                    l_tri = loss_tri(feats[0], labels) + 0.5 * (loss_tri(feats[1], labels) + loss_tri(feats[2], labels))
                    l_bg = loss_bg(features_attended)

                    # 【新增】计算 Center Loss
                    # 权重通常设为 0.0005，使用 Global Feature (feats[0])
                    l_center = loss_center(feats[0], labels)

                    bg_weight = cfg['SOLVER'].get('BG_LOSS_WEIGHT', 0.1)

                    # 【修改】加入 Center Loss 到总 Loss
                    total_loss = l_id + l_tri + bg_weight * l_bg + 0.0005 * l_center

                scaler.scale(total_loss).backward()

                # 【修改】更新两个优化器
                scaler.step(optimizer)
                scaler.step(optimizer_center)  # 更新 Center 参数
                scaler.update()

                current_loss = total_loss.item()
                total_loss_meter += current_loss

                progress.update(epoch_task, advance=1, loss=f"Loss: {current_loss:.4f}")

            progress.remove_task(epoch_task)
            progress.update(overall_task, advance=1)

            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            avg_loss = total_loss_meter / len(train_loader)

            progress.console.print(
                f"[bold cyan]Epoch {epoch + 1:03d}/{epochs}[/bold cyan] - "
                f"[yellow]Avg Loss: {avg_loss:.4f}[/yellow] - "
                f"[white]LR: {current_lr:.6f}[/white]"
            )

            # 验证环节
            if (epoch + 1) % eval_interval == 0:
                progress.console.print(f"[bold yellow]Evaluating Epoch {epoch + 1}...[/bold yellow]")

                try:
                    # =======================================================
                    # 【实验组 1】默认参数 (Standard) -> 用于保存最佳模型
                    # =======================================================
                    progress.console.print(
                        f"[bold cyan]>> Testing Parameters (k1=20, λ=0.3)...[/bold cyan]")
                    # 这里使用默认参数计算
                    cmc, mAP = evaluate(model, query_loader, gallery_loader, k1=20, lambda_value=0.3)

                    rank1 = cmc[0]
                    rank5 = cmc[4]
                    rank10 = cmc[9]

                    # --- 表格输出 ---
                    table = Table(title=f"Epoch {epoch + 1} - Result", box=box.ROUNDED)
                    table.add_column("Metric", justify="center", style="cyan")
                    table.add_column("Value", justify="center", style="green")
                    table.add_row("mAP", f"{mAP:.2%}")
                    table.add_row("Rank-1", f"{rank1:.2%}")
                    table.add_row("Rank-5", f"{rank5:.2%}")
                    table.add_row("Rank-10", f"{rank10:.2%}")
                    progress.console.print(table)

                    # --- 保存逻辑 ---
                    if mAP > best_map:
                        best_map = mAP
                        torch.save(model.state_dict(), f"{cfg['OUTPUT_DIR']}/best_model_mAP.pth")
                        progress.console.print(f"[bold green]Best mAP model saved (mAP: {mAP:.2%})[/bold green]")

                    if rank1 > best_rank1:
                        best_rank1 = rank1
                        torch.save(model.state_dict(), f"{cfg['OUTPUT_DIR']}/best_model_rank1.pth")
                        # progress.console.print(f"[bold green]Best Rank-1 model saved (Rank-1: {rank1:.2%})[/bold green]")

                except Exception as e:
                    progress.console.print(f"[bold red]Evaluation failed: {e}[/bold red]")
                    import traceback
                    progress.console.print(traceback.format_exc())  # 打印详细报错
                    model.train()

                model.train()

    torch.save(model.state_dict(), f"{cfg['OUTPUT_DIR']}/last_model.pth")
    console.print(f"[bold white]Last epoch model saved to {cfg['OUTPUT_DIR']}/last_model.pth[/bold white]")

    console.print("[bold green]Training Finished.[/bold green]")


if __name__ == '__main__':
    main()