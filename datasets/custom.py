# -*- coding: utf-8 -*-
# 文件：datasets/custom.py
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torch

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG", ".JPEG"}

class CustomSegmentation(Dataset):
    """
    通用语义分割数据集读取器（与 main.py 的参数对齐）：
    - root/img_folder/{train,val}/*
    - root/mask_folder/{train,val}/*.png（或由 --mask_suffix 指定）
    - 可选：root/{train_list.txt,val_list.txt} 双列清单：<img_rel> <mask_rel>
    transform: 需兼容 (PIL.Image, PIL.Image) -> (Tensor[C,H,W], Tensor[H,W])
    返回：image(float32, 已标准化), mask(long，值∈[0..K-1]或255为忽略)
    """
    def __init__(self,
                 root: str,
                 split: str = "train",
                 transform=None,
                 num_classes: Optional[int] = None,
                 img_folder: str = "images",
                 mask_folder: str = "masks_png",
                 mask_suffix: str = ".png",
                 file_list: Optional[str] = None,
                 id_to_trainid=None,
                 void_ids: Optional[List[int]] = None):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.num_classes = num_classes
        self.img_dir = self.root / img_folder / split
        self.mask_dir = self.root / mask_folder / split
        self.mask_suffix = mask_suffix
        self.void_ids = set(void_ids or [255])

        # 构建样本对 (img_path, mask_path)
        self.items: List[Tuple[Path, Path]] = []
        if file_list is not None:
            list_path = Path(file_list)
            if not list_path.is_absolute():
                list_path = self.root / file_list
            if not list_path.exists():
                raise FileNotFoundError(f"file_list 不存在: {list_path}")
            with open(list_path, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    parts = ln.split()
                    if len(parts) < 2:
                        continue
                    img_rel, msk_rel = parts[:2]
                    ip = self.root / img_rel
                    mp = self.root / msk_rel
                    if ip.exists() and mp.exists():
                        self.items.append((ip, mp))
        else:
            if not self.img_dir.exists():
                raise FileNotFoundError(f"图像目录不存在: {self.img_dir}")
            for p in sorted(self.img_dir.iterdir()):
                if p.suffix in IMG_EXTS:
                    mask_p = self.mask_dir / f"{p.stem}{self.mask_suffix}"
                    if mask_p.exists():
                        self.items.append((p, mask_p))

        if len(self.items) == 0:
            raise RuntimeError(
                f"[CustomSegmentation] 未找到样本。root={self.root}, split={self.split}, "
                f"img_dir={self.img_dir}, mask_dir={self.mask_dir}, file_list={file_list}"
            )

    def __len__(self):
        return len(self.items)

    def _load_image(self, p: Path) -> Image.Image:
        return Image.open(p).convert("RGB")

    def _load_mask(self, p: Path) -> Image.Image:
        # 保持索引/灰度；不要转成 RGB
        m = Image.open(p)
        if m.mode not in ("P", "L"):
            m = m.convert("L")
        return m

    def __getitem__(self, idx: int):
        img_path, mask_path = self.items[idx]
        img = self._load_image(img_path)
        mask = self._load_mask(mask_path)

        if self.transform is not None:
            img, mask = self.transform(img, mask)

        # ensure mask is long (CrossEntropyLoss requires it)
        if isinstance(mask, torch.Tensor):
            if mask.dtype != torch.long:
                mask = mask.long()
        else:
            mask = torch.from_numpy(np.array(mask, dtype="int64"))

        return img, mask

    # 可选：用于可视化的调色板映射（与 main.py 的兜底 decode 一致即可）
    @staticmethod
    def decode_target(mask_np):
        import numpy as np
        base_colors = [
            (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0),
            (0, 0, 128), (128, 0, 128), (0, 128, 128), (128, 128, 128),
        ]
        num_classes_guess = max(1, int(mask_np.max() if mask_np.size > 0 else 1) + 1)
        palette = np.zeros((num_classes_guess + 1, 3), dtype=np.uint8)
        for i in range(num_classes_guess):
            palette[i] = base_colors[i % len(base_colors)]
        h, w = mask_np.shape
        color = np.zeros((h, w, 3), dtype=np.uint8)
        ids = np.unique(mask_np)
        for cid in ids:
            if cid == 255:
                color[mask_np == cid] = (0, 0, 0)
            elif 0 <= cid < palette.shape[0]:
                color[mask_np == cid] = palette[cid]
            else:
                color[mask_np == cid] = (100, 100, 100)
        return color
