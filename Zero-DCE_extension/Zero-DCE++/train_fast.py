"""
Zero-DCE++ fast training: pre-cache images in RAM, train on GPU.
Also includes benchmark and ONNX export.
"""
import argparse
import os
import sys
import time
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import model
import Myloss


class CachedDataset(torch.utils.data.Dataset):
    """Load all images into RAM once, return tensors directly."""

    def __init__(self, image_dir, img_size=512):
        paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) +
                        glob.glob(os.path.join(image_dir, "*.png")))
        self.tensors = []
        print(f"Loading {len(paths)} images at {img_size}x{img_size} into RAM...")
        for i, p in enumerate(paths):
            img = Image.open(p).convert("RGB")
            img = img.resize((img_size, img_size), Image.LANCZOS)
            t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
            self.tensors.append(t)
            if (i + 1) % 500 == 0:
                print(f"  loaded {i+1}/{len(paths)}")
        print(f"Cached {len(self.tensors)} images in RAM.")

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        return self.tensors[idx]


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    DCE_net = model.enhance_net_nopool(args.scale_factor).to(device)
    if args.pretrain and os.path.exists(args.pretrain):
        DCE_net.load_state_dict(torch.load(args.pretrain, map_location="cpu"))
        print(f"Loaded pretrained: {args.pretrain}")

    dataset = CachedDataset(args.data, args.img_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True
    )

    L_color = Myloss.L_color()
    L_spa = Myloss.L_spa()
    L_exp = Myloss.L_exp(16)
    L_TV = Myloss.L_TV()

    optimizer = torch.optim.Adam(DCE_net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    best_loss = float("inf")
    iters_per_epoch = len(loader)

    print(f"\nTraining: {args.epochs} epochs, {iters_per_epoch} iters/epoch, "
          f"batch={args.batch}, img={args.img_size}x{args.img_size}")
    print("-" * 60)

    for epoch in range(args.epochs):
        DCE_net.train()
        epoch_loss = 0.0
        t0 = time.time()

        for img_low in loader:
            img_low = img_low.to(device)
            enhanced, A = DCE_net(img_low)

            loss_tv = 1600 * L_TV(A)
            loss_spa = torch.mean(L_spa(enhanced, img_low))
            loss_col = 5 * torch.mean(L_color(enhanced))
            loss_exp = 10 * torch.mean(L_exp(enhanced, 0.6))
            loss = loss_tv + loss_spa + loss_col + loss_exp

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(DCE_net.parameters(), 0.1)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        epoch_loss /= iters_per_epoch
        elapsed = time.time() - t0

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(DCE_net.state_dict(), os.path.join(args.save_dir, "best.pth"))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            torch.save(DCE_net.state_dict(),
                       os.path.join(args.save_dir, f"Epoch{epoch}.pth"))

        print(f"Epoch {epoch+1:3d}/{args.epochs}  loss={epoch_loss:.4f}  "
              f"best={best_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"time={elapsed:.1f}s")

    torch.save(DCE_net.state_dict(), os.path.join(args.save_dir, "final.pth"))
    print(f"\nTraining done. Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to {args.save_dir}/")
    return DCE_net


def benchmark(ckpt_path, scale_factor=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = model.enhance_net_nopool(scale_factor).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    net.eval()

    print("\nBenchmark (GPU):")
    for W, H in [(256, 256), (512, 512), (640, 480)]:
        x = torch.randn(1, 3, H, W, device=device)
        with torch.no_grad():
            for _ in range(5):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            N = 50
            for _ in range(N):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.time() - t0) / N * 1000
        print(f"  {W}x{H}: {ms:.1f} ms ({1000/ms:.0f} FPS)")


def export_onnx(ckpt_path, output_path, img_size=256, scale_factor=1):
    net = model.enhance_net_nopool(scale_factor)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    net.eval()

    x = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        net, x, output_path,
        input_names=["input"],
        output_names=["enhanced", "curve_params"],
        opset_version=11,
        dynamic_axes={"input": {2: "height", 3: "width"},
                      "enhanced": {2: "height", 3: "width"},
                      "curve_params": {2: "height", 3: "width"}},
    )
    size_kb = os.path.getsize(output_path) / 1024
    print(f"ONNX exported: {output_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train_data/")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--scale_factor", type=int, default=1)
    p.add_argument("--save_dir", default="snapshots_fast/")
    p.add_argument("--pretrain", default=None)
    p.add_argument("--benchmark_only", action="store_true")
    p.add_argument("--export_onnx", action="store_true")
    p.add_argument("--onnx_path", default="zero_dce_pp.onnx")
    p.add_argument("--onnx_size", type=int, default=256)
    args = p.parse_args()

    if args.benchmark_only:
        ckpt = args.pretrain or os.path.join(args.save_dir, "best.pth")
        benchmark(ckpt, args.scale_factor)
    elif args.export_onnx:
        ckpt = args.pretrain or os.path.join(args.save_dir, "best.pth")
        export_onnx(ckpt, args.onnx_path, args.onnx_size, args.scale_factor)
    else:
        net = train(args)
        ckpt = os.path.join(args.save_dir, "best.pth")
        benchmark(ckpt, args.scale_factor)
        export_onnx(ckpt, args.onnx_path, args.onnx_size, args.scale_factor)
