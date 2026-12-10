import os
import time
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0

    for src, tgt_in, tgt_out in loader:
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        tgt_out = tgt_out.to(device)

        optimizer.zero_grad()
        logits = model(src, tgt_in)  # (B, L_tgt, V)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()

        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0

    for src, tgt_in, tgt_out in loader:
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        tgt_out = tgt_out.to(device)

        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()

    return total_loss / len(loader)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    config: dict | None = None,
) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config or {},
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str = "cpu",
) -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    tgt_pad_id: int,
    lr: float = 1e-3,
    max_epochs: int = 10,
    device: torch.device | str = "cuda" if torch.cuda.is_available() else "cpu",
    save_path: str | None = None,
    config: dict | None = None,
    clip_norm: float = 1.0,
) -> dict:
    device = torch.device(device)
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_losses": [],
        "val_losses": [],
        "epoch_times": [],
        "total_time": 0.0,
        "avg_epoch_time": 0.0,
        "best_val_loss": float("inf"),
        "best_epoch": 0,
        "num_params": count_parameters(model),
    }

    total_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_start = time.perf_counter()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, clip_norm)
        val_loss = evaluate_loss(model, val_loader, criterion, device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - ep_start

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["epoch_times"].append(ep_time)

        marker = ""
        if val_loss < history["best_val_loss"]:
            history["best_val_loss"] = val_loss
            history["best_epoch"] = epoch
            if save_path is not None:
                save_checkpoint(save_path, model, optimizer, epoch, val_loss, config)
                marker = " *"

        print(
            f"Epoch {epoch:02d}/{max_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"time={ep_time:.2f}s{marker}"
        )

    history["total_time"] = time.perf_counter() - total_start
    history["avg_epoch_time"] = sum(history["epoch_times"]) / len(history["epoch_times"])
    return history
