import os
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image


class MarketDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        自定义 Dataset 用于读取 Market-1501 原生平铺格式
        文件名格式: 0001_c1s1_001051_00.jpg
        """
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '*.jpg')))

        # 解析数据
        self.data = []
        pattern = re.compile(r'([-\d]+)_c(\d)')

        all_pids = {}

        for img_path in self.image_paths:
            fname = os.path.basename(img_path)
            # 过滤掉非jpg和干扰项
            if not fname.endswith('.jpg') or fname.startswith('-1'):
                continue

            pid, camid = map(int, pattern.search(fname).groups())
            if pid == -1: continue  # 垃圾桶类丢弃

            if pid not in all_pids:
                all_pids[pid] = len(all_pids)  # 重新映射 PID 从 0 开始

            label = all_pids[pid]
            self.data.append((img_path, label))

        self.classes = list(all_pids.keys())
        print(f"Dataset loaded: {len(self.data)} images, {len(self.classes)} IDs.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_path, label = self.data[index]
        img = Image.open(img_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, label


def train_collate_fn(batch):
    imgs, pids = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids


def make_dataloader(cfg):
    train_transforms = T.Compose([
        T.Resize(cfg['INPUT']['SIZE_TRAIN']),
        T.RandomHorizontalFlip(p=cfg['INPUT']['PROB']),
        T.Pad(cfg['INPUT']['PADDING']),
        T.RandomCrop(cfg['INPUT']['SIZE_TRAIN']),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False),
    ])

    # 自动拼接路径：ROOT_DIR + bounding_box_train
    # 注意：这里去掉了多余的 /market1501/ 中间层
    train_dir = os.path.join(cfg['DATASETS']['ROOT_DIR'], 'bounding_box_train')

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"找不到训练集路径: {train_dir}，请检查 config 中的 ROOT_DIR 是否正确！")

    train_set = MarketDataset(train_dir, transform=train_transforms)
    num_classes = len(train_set.classes)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg['DATALOADER']['BATCH_SIZE'],
        shuffle=True,
        num_workers=cfg['DATALOADER']['NUM_WORKERS'],
        collate_fn=train_collate_fn,
        pin_memory=True
    )

    return train_loader, num_classes