"""Pre-trained torchvision ViT-B/16 adapted for CASIA2 authentic/tampered classification.

The dataset in ``src/preprocessing.py`` yields tensors in [0, 1] without
normalization, so ImageNet normalization is applied inside ``forward``. That
keeps the data pipeline shared with the CNN models unchanged. Use
``image_size=224`` in ``get_dataloaders`` (the default), since the pre-trained
positional embeddings expect a 14x14 patch grid.
"""

import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


def _resolve_device(device):
    if device is None:
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        return 'cpu'
    return device


class ViTClassifier(nn.Module):
    """ViT-B/16 (ImageNet-1k weights) with a new classification head.

    Args:
        n_classes: number of output classes.
        pretrained: load ImageNet-1k weights.
        trainable_blocks: how many of the last encoder blocks to fine-tune.
            ``0`` trains only the head (linear probe); ``None`` or ``12``
            fine-tunes the whole backbone.
        dropout: dropout before the new head.
    """

    def __init__(self, n_classes=2, pretrained=True, trainable_blocks=4, dropout=0.1):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = vit_b_16(weights=weights)

        hidden_dim = self.backbone.heads.head.in_features
        self.backbone.heads = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        nn.init.zeros_(self.backbone.heads[1].weight)
        nn.init.zeros_(self.backbone.heads[1].bias)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.set_trainable_blocks(trainable_blocks)

    def set_trainable_blocks(self, trainable_blocks):
        """Freeze the backbone except the last ``trainable_blocks`` encoder blocks and the head."""
        blocks = self.backbone.encoder.layers
        n_blocks = len(blocks)
        if trainable_blocks is None:
            trainable_blocks = n_blocks
        trainable_blocks = max(0, min(trainable_blocks, n_blocks))
        full = trainable_blocks == n_blocks

        for p in self.backbone.parameters():
            p.requires_grad = full

        for block in list(blocks)[n_blocks - trainable_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
        if trainable_blocks > 0:
            # final LayerNorm sits between the last block and the head
            for p in self.backbone.encoder.ln.parameters():
                p.requires_grad = True
        for p in self.backbone.heads.parameters():
            p.requires_grad = True

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.backbone(x)

    def _param_groups(self, lr, backbone_lr, weight_decay):
        head, backbone_decay, backbone_no_decay = [], [], []
        for name, p in self.backbone.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('heads.'):
                head.append(p)
            elif p.ndim < 2 or 'pos_embedding' in name or 'class_token' in name:
                backbone_no_decay.append(p)
            else:
                backbone_decay.append(p)
        groups = [{'params': head, 'lr': lr, 'weight_decay': weight_decay}]
        if backbone_decay:
            groups.append({'params': backbone_decay, 'lr': backbone_lr, 'weight_decay': weight_decay})
        if backbone_no_decay:
            groups.append({'params': backbone_no_decay, 'lr': backbone_lr, 'weight_decay': 0.0})
        return groups

    def fit(
        self,
        train_loader,
        val_loader,
        epochs=10,
        lr=1e-3,
        backbone_lr=1e-5,
        weight_decay=0.05,
        warmup_epochs=1,
        label_smoothing=0.1,
        use_amp=True,
        device=None,
        save_path='models/best_vit_model.pth',
    ):
        """Fine-tune with AdamW, linear warmup + cosine decay, and mixed precision on CUDA.

        The head uses ``lr``; unfrozen backbone parameters use the smaller
        ``backbone_lr`` so the pre-trained features are not destroyed.
        """
        device = _resolve_device(device)
        self.to(device)
        use_amp = use_amp and device == 'cuda'

        optimizer = torch.optim.AdamW(self._param_groups(lr, backbone_lr, weight_decay))
        steps_per_epoch = max(len(train_loader), 1)
        total_steps = epochs * steps_per_epoch
        warmup_steps = min(warmup_epochs * steps_per_epoch, max(total_steps - 1, 0))
        schedulers = []
        if warmup_steps > 0:
            schedulers.append(torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_steps))
        schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - warmup_steps, 1)))
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers, milestones=[warmup_steps] if warmup_steps > 0 else [])

        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        eval_criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        best_val_loss = float('inf')
        best_model = None
        history = {'train_loss': [], 'train_accuracy': [], 'val_loss': [], 'val_accuracy': []}

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(epochs):
            epoch_start = time.time()
            self.train()
            train_loss = 0.0
            train_correct = 0
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).long()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                    output = self(images)
                    loss = criterion(output, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                train_loss += loss.item()
                train_correct += (output.argmax(dim=1) == labels).sum().item()

            val_loss, val_accuracy = self.evaluate(val_loader, eval_criterion, device, use_amp)

            train_loss /= steps_per_epoch
            train_accuracy = train_correct / max(len(train_loader.dataset), 1)

            history['train_loss'].append(train_loss)
            history['train_accuracy'].append(train_accuracy)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_accuracy)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = copy.deepcopy(self.state_dict())
                if save_path is not None:
                    torch.save(best_model, save_path)

            print(
                f'Epoch {epoch + 1}/{epochs}, '
                f'Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, '
                f'Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, '
                f'Time: {time.time() - epoch_start:.0f}s',
                flush=True,
            )

        return history, best_model

    def evaluate(self, loader, criterion=None, device=None, use_amp=True):
        device = _resolve_device(device)
        self.to(device)
        use_amp = use_amp and device == 'cuda'
        criterion = criterion or nn.CrossEntropyLoss()
        self.eval()
        total_loss = 0.0
        correct = 0
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).long()
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                    output = self(images)
                    loss = criterion(output.float(), labels)
                total_loss += loss.item()
                correct += (output.argmax(dim=1) == labels).sum().item()
        return total_loss / max(len(loader), 1), correct / max(len(loader.dataset), 1)

    def predict(self, images, device=None):
        device = _resolve_device(device)
        self.to(device)
        self.eval()
        with torch.no_grad():
            return self(images.to(device)).argmax(dim=1)


class ViTAnySize(ViTClassifier):
    """ViTClassifier that accepts any input whose sides are multiples of 16.

    The pre-trained 14x14 grid of positional embeddings is resized (bicubic)
    to the input's patch grid, e.g. 16x24 for a 256x384 image. For 224x224
    inputs this is the identity, so the model equals ViTClassifier.
    """

    def _pos_embedding(self, gh, gw):
        pe = self.backbone.encoder.pos_embedding
        cls, grid = pe[:, :1], pe[:, 1:]
        g = int(round(grid.shape[1] ** 0.5))
        if (gh, gw) == (g, g):
            return pe
        grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
        grid = nn.functional.interpolate(grid, size=(gh, gw), mode='bicubic', align_corners=False)
        return torch.cat([cls, grid.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, x):
        x = (x - self.mean) / self.std
        b = self.backbone
        x = b.conv_proj(x)
        gh, gw = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([b.class_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self._pos_embedding(gh, gw)
        x = b.encoder.ln(b.encoder.layers(b.encoder.dropout(x)))
        return b.heads(x[:, 0])
