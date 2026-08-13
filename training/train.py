import numpy as np
import torch


def train_step(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler=None,
):
    total_loss, correct, total = 0.0, 0, 0

    model.train()
    for X, y in data_loader:
        X, y = X.to(device), y.to(device)

        with torch.autocast(device.type, enabled=scaler is not None):
            y_pred = model(X)
            loss = loss_fn(y_pred, y)

        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (y_pred.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, 100 * correct / total


def test_step(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
):
    total_loss, total = 0.0, 0
    y_true, y_pred = [], []

    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)

            logits = model(X)

            total_loss += loss_fn(logits, y).item() * y.size(0)
            total += y.size(0)
            y_true.append(y.cpu().numpy())
            y_pred.append(logits.argmax(dim=1).cpu().numpy())

    return total_loss / total, np.concatenate(y_true), np.concatenate(y_pred)
