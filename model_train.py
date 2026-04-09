'''
Haptic Autoencoder - trained on images from the VisGel dataset and uses the DeepJSCC architecture as a baseline. 
Please note that the below was used with a high-RAM A100 Google Colab instance, with all files converted to .tar archive files 
ready to be pulled from Google Drive storage.

'''


import os
import glob
import math
import shutil
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from PIL import Image

!pip install pytorch-msssim webdataset
from pytorch_msssim import ssim
import webdataset as wds
from google.colab import drive, runtime

drive.mount('/content/drive')
# check if tar files are in local instance storage
if not os.path.exists('/content/dataset') or not glob.glob('/content/dataset/*.tar'):
    print("Copying shards to local SSD (first run)...")
    os.makedirs('/content/dataset/', exist_ok=True)
    !cp /content/drive/MyDrive/YOUR_PROJECT_FOLDER/shards/*.tar /content/dataset/
else:
    n = len(glob.glob('/content/dataset/*.tar'))
    print(f"Found {n} shards already on SSD, skipping copy.")

# Note: choice of parameters is aggressive due to access to high RAM A100 instance. Other GPUs will not be able to handle 128 batch size and high number of workers with such large images
TRAIN_TAR_URL       = '/content/dataset/dataset-{000..034}.tar'
VAL_TAR_URL         = '/content/dataset/dataset-{035..043}.tar'
BATCH_SIZE          = 128
TIME_LIMIT_HRS      = 7
BOTTLENECK_CHANNELS = 32
LEARNING_RATE       = 1e-4
EPOCHS              = 6
SNR_DB_MIN          = 0
SNR_DB_MAX          = 30
CHECKPOINT_BEST     = '/content/drive/MyDrive/YOUR_PROJECT_FOLDER/best_model.pth'
CHECKPOINT_LATEST   = '/content/drive/MyDrive/YOUR_PROJECT_FOLDER/latest_checkpoint.pth'
INPUT_H             = 704
INPUT_W             = 896
TRAIN_SAMPLES       = 350000
STEPS_PER_EPOCH     = TRAIN_SAMPLES // BATCH_SIZE
NORM_MEAN           = [0.5, 0.5, 0.5]
NORM_STD            = [0.5, 0.5, 0.5]


# convert input to dimensions which are multiples of 32 for autoencoder compatible
transform = transforms.Compose([
    transforms.Resize((INPUT_H, INPUT_W)),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])

train_dataset = (
    wds.WebDataset(TRAIN_TAR_URL, resampled=True, handler=wds.warn_and_continue)
    .shuffle(1000)
    .decode("pil", handler=wds.warn_and_continue)
    .to_tuple("jpg")
    .map_tuple(transform)
    .batched(BATCH_SIZE, partial=False)
    .with_epoch(STEPS_PER_EPOCH)
)

val_dataset = (
    wds.WebDataset(VAL_TAR_URL, resampled=False, handler=wds.warn_and_continue)
    .decode("pil", handler=wds.warn_and_continue)
    .to_tuple("jpg")
    .map_tuple(transform)
    .batched(BATCH_SIZE, partial=False)
)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=None, num_workers=8, pin_memory=True, prefetch_factor=4
)
val_loader = torch.utils.data.DataLoader(
    val_dataset, batch_size=None, num_workers=8, pin_memory=True, prefetch_factor=4
)


class AWGNChannel(nn.Module):
    def forward(self, z, snr_db: float):
        z_f32 = z.float()
        sig_power = z_f32.pow(2).mean()
        z_norm = z_f32 / (sig_power.sqrt() + 1e-8)
        noise_std = (1.0 / (10.0 ** (snr_db / 10.0))) ** 0.5
        noise = torch.randn_like(z_norm) * noise_std
        return (z_norm + noise).to(z.dtype)


class HapticAutoencoder(nn.Module):
    def __init__(self, bottleneck_channels):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3,   32,  4, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.Conv2d(32,  64,  4, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.Conv2d(64,  128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, 4, stride=2, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, bottleneck_channels, 3, padding=1),
            nn.Tanh(),
        )

        self.channel = AWGNChannel()

        self.decoder = nn.Sequential(
            nn.Conv2d(bottleneck_channels, 512, 3, padding=1),    nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64,  4, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64,  32,  4, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32,  3,   4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x, snr_db: float):
        z = self.encoder(x)
        return self.decoder(self.channel(z, snr_db))

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # only need early spatial features, deeper layers are too biased by pre-train
        self.stage1 = nn.Sequential(*list(resnet.children())[:4]).float()
        self.stage2 = nn.Sequential(*list(resnet.children())[4:5]).float()
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, prd, gt):
        prd, gt = prd.float(), gt.float()
        # downsample to save memory and still matches typical ResNet input
        prd = F.interpolate(prd, scale_factor=0.5, mode='bilinear', align_corners=False)
        gt  = F.interpolate(gt,  scale_factor=0.5, mode='bilinear', align_corners=False)
        # normalisation to convert range from [-1, 1] (tanh) to [0,1] for Resnet input
        prd = prd * 0.5 + 0.5
        gt  = gt  * 0.5 + 0.5

        loss = 0.0
        for stage in [self.stage1, self.stage2]:
            prd = stage(prd)
            gt  = stage(gt)
            loss += F.mse_loss(prd, gt)
        return loss


class CombinedLoss(nn.Module):
    def __init__(self, perc_weight=0.08, ssim_weight=0.3, l1_weight=0.05):
        super().__init__()
        self.perceptual = PerceptualLoss()
        self.w_perc = perc_weight
        self.w_ssim = ssim_weight
        self.w_l1   = l1_weight

    def forward(self, prd, gt):
        l1_loss = F.l1_loss(prd, gt)

        with torch.cuda.amp.autocast(enabled=False):
            prd_01 = (prd.float() * 0.5 + 0.5).clamp(0.0, 1.0)
            gt_01  = (gt.float()  * 0.5 + 0.5).clamp(0.0, 1.0)
            ssim_loss = 1.0 - ssim(prd_01, gt_01, data_range=1.0, size_average=True)

        with torch.cuda.amp.autocast(enabled=False):
            perc_loss = self.perceptual(prd.float(), gt.float())

        total = self.w_l1 * l1_loss + self.w_ssim * ssim_loss + self.w_perc * perc_loss
        terms = {
            'l1':         (self.w_l1   * l1_loss).item(),
            'ssim':       (self.w_ssim * ssim_loss).item(),
            'perceptual': (self.w_perc * perc_loss).item(),
        }
        return total, terms


def save_checkpoint(model, optimizer, scaler, epoch, best_val_loss, path):
    torch.save({
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict':    scaler.state_dict(),
        'best_val_loss':        best_val_loss,
    }, path)


def load_checkpoint(model, optimizer, scaler, path):
    if not os.path.exists(path):
        return 0, float('inf')
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scaler.load_state_dict(ckpt['scaler_state_dict'])
    print(f"Resumed from epoch {ckpt['epoch']}.")
    return ckpt['epoch'] + 1, ckpt.get('best_val_loss', float('inf'))


def sample_snr(snr_min, snr_max):
    return snr_min + torch.rand(1).item() * (snr_max - snr_min)


def get_cosine_snr_min(epoch, total_epochs, snr_min_final, snr_max):
    # gradually expose the model to lower SNRs as training progresses (cosine annealing scheme)
    progress = min((epoch + 1) / total_epochs, 1.0)
    factor = (1 - math.cos(math.pi * progress)) / 2
    return snr_max - factor * (snr_max - snr_min_final)

def calculate_psnr(prd, gt):
    prd_01 = (prd.detach().float() * 0.5 + 0.5).clamp(0, 1)
    gt_01  = (gt.detach().float()  * 0.5 + 0.5).clamp(0, 1)
    mse = F.mse_loss(prd_01, gt_01)
    return 10.0 * torch.log10(1.0 / (mse + 1e-8))


def train_epoch(model, optimizer, scheduler, criterion, dataloader, device, scaler,
                snr_min, snr_max, epoch, writer, run_start_time):
    model.train()
    total_loss = 0.0
    total_psnr = 0.0
    term_totals = {'l1': 0.0, 'ssim': 0.0, 'perceptual': 0.0}
    count = 0

    for batch in dataloader:
        if count >= STEPS_PER_EPOCH:
            break
        # prevent usage of extra compute units in case of slow training but no explicit failure
        if (time.time() - run_start_time) / 3600 >= TIME_LIMIT_HRS:
            tqdm.write(f"  Time limit hit at step {count}, stopping epoch early.")
            break

        (inputs,) = batch
        inputs = inputs.to(device, non_blocking=True)
        snr_db = sample_snr(snr_min, snr_max)

        optimizer.zero_grad(set_to_none=True)
        with autocast():
            outputs = model(inputs, snr_db)
            loss, loss_terms = criterion(outputs, inputs)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()  # considers adjusting learning rate per batch

        total_loss += loss.item()
        total_psnr += calculate_psnr(outputs, inputs).item()
        for k, v in loss_terms.items():
            term_totals[k] += v
        count += 1

        # logging to Tensorboard and outputting key metrics every 500 steps
        if count % 500 == 0:
            avg_loss  = total_loss / count
            avg_psnr  = total_psnr / count
            avg_terms = {k: v / count for k, v in term_totals.items()}
            global_step = epoch * STEPS_PER_EPOCH + count

            tqdm.write(
                f"  [{epoch+1}] step {count}/{STEPS_PER_EPOCH} "
                f"loss={avg_loss:.4f} psnr={avg_psnr:.2f}dB snr={snr_db:.1f}dB | "
                f"l1={avg_terms['l1']:.4f} ssim={avg_terms['ssim']:.4f} perc={avg_terms['perceptual']:.4f}"
            )

            writer.add_scalar('Loss/train_step',     avg_loss,                   global_step)
            writer.add_scalar('Metrics/PSNR_train',  avg_psnr,                   global_step)
            writer.add_scalar('SNR/sampled_db',      snr_db,                     global_step)
            writer.add_scalar('LR/step',             scheduler.get_last_lr()[0], global_step)
            writer.add_scalar('LossTerm/l1',         avg_terms['l1'],            global_step)
            writer.add_scalar('LossTerm/ssim',       avg_terms['ssim'],          global_step)
            writer.add_scalar('LossTerm/perceptual', avg_terms['perceptual'],    global_step)

            gt_img   = (inputs[0:1] * 0.5 + 0.5).clamp(0, 1)
            prd_img  = (outputs[0:1].detach() * 0.5 + 0.5).clamp(0, 1)
            diff     = torch.abs(gt_img - prd_img) * 5.0
            writer.add_image('Visual/GT_vs_Recon_vs_Diff(x5)',
                             torch.cat([gt_img, prd_img, diff], dim=3)[0], global_step)

    return total_loss / count


def evaluate_epoch(model, criterion, dataloader, device, snr_db=10.0, epoch=0, writer=None):
    if dataloader is None:
        return 0.0
    model.eval()
    total_loss  = 0.0
    term_totals = {'l1': 0.0, 'ssim': 0.0, 'perceptual': 0.0}
    count = 0

    with torch.no_grad():
        for batch in dataloader:
            (inputs,) = batch
            inputs = inputs.to(device, non_blocking=True)
            with autocast():
                outputs = model(inputs, snr_db)
                loss, loss_terms = criterion(outputs, inputs)
            total_loss += loss.item()
            for k, v in loss_terms.items():
                term_totals[k] += v
            count += 1

            # output loss breakdown and log to Tensorboard every 300 steps, more often due to smaller dataset size
            if count % 300 == 0:
                avg_loss  = total_loss / count
                avg_terms = {k: v / count for k, v in term_totals.items()}
                tqdm.write(
                    f"  val step {count} loss={avg_loss:.4f} "
                    f"l1={avg_terms['l1']:.4f} ssim={avg_terms['ssim']:.4f} perc={avg_terms['perceptual']:.4f}"
                )
                if writer is not None:
                    gs = epoch * count
                    writer.add_scalar('Loss/val_step',           avg_loss,               gs)
                    writer.add_scalar('LossTerm/val_l1',         avg_terms['l1'],        gs)
                    writer.add_scalar('LossTerm/val_ssim',       avg_terms['ssim'],      gs)
                    writer.add_scalar('LossTerm/val_perceptual', avg_terms['perceptual'],gs)

    return total_loss / count if count > 0 else 0.0


def run_training(params, train_loader, val_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True
    print(f"device={device}  steps/epoch={STEPS_PER_EPOCH:,}")

    writer = SummaryWriter(log_dir="runs/haptic_awgn_autoencoder")
    writer.add_text('config', str(params))

    model     = HapticAutoencoder(bottleneck_channels=params['BOTTLENECK_CHANNELS']).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=params['LEARNING_RATE'])
    criterion = CombinedLoss().to(device)
    scaler    = GradScaler()

    total_steps = params['EPOCHS'] * STEPS_PER_EPOCH
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=10.0,
        final_div_factor=1e4,
    )

    # sanity-check VRAM before committing to a full run
    try:
        dummy = torch.randn(128, 3, INPUT_H, INPUT_W).to(device)
        with autocast():
            out = model(dummy, snr_db=10.0)
            loss, _ = criterion(out, dummy)
        del dummy, out, loss
        torch.cuda.empty_cache()
        print(f"VRAM check ok — peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    except torch.cuda.OutOfMemoryError:
        print("OOM at batch 128 — lower BATCH_SIZE before continuing")

    run_start_time = time.time()
    start_epoch, best_val_loss = load_checkpoint(model, optimizer, scaler, CHECKPOINT_LATEST)
    if start_epoch > 0:
        print(f"Continuing from epoch {start_epoch}, best val loss so far: {best_val_loss:.4f}")

    try:
        with tqdm(range(start_epoch, params['EPOCHS']), desc="epochs", unit="ep") as pbar:
            for epoch in pbar:
                t0 = time.time()

                snr_min = get_cosine_snr_min(
                    epoch, params['EPOCHS'], params['SNR_DB_MIN'], params['SNR_DB_MAX']
                )
                writer.add_scalar('SNR/min_scheduled', snr_min, epoch)
                tqdm.write(f"Epoch {epoch+1}: SNR range [{snr_min:.1f}, {params['SNR_DB_MAX']}] dB")

                train_loss = train_epoch(
                    model, optimizer, scheduler, criterion,
                    train_loader, device, scaler,
                    snr_min, params['SNR_DB_MAX'], epoch, writer, run_start_time
                )

                val_loss = evaluate_epoch(
                    model, criterion, val_loader, device, snr_min, epoch=epoch, writer=writer
                )

                save_checkpoint(model, optimizer, scaler, epoch, best_val_loss, CHECKPOINT_LATEST)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, optimizer, scaler, epoch, best_val_loss, CHECKPOINT_BEST)
                    tqdm.write(f"  new best val loss {best_val_loss:.4f}")

              # log to Tensorboard
                writer.add_scalar('Loss/train', train_loss, epoch)
                writer.add_scalar('Loss/val',   val_loss,   epoch)
                writer.add_scalar('LR/epoch',   scheduler.get_last_lr()[0], epoch)

                pbar.set_postfix(
                    time=f"{(time.time()-t0)/60:.1f}m",
                    tr=f"{train_loss:.4f}",
                    val=f"{val_loss:.4f}",
                    best=f"{best_val_loss:.4f}",
                )

    except KeyboardInterrupt:
        print("Stopped early — checkpoint saved.")
    except Exception as e:
        print(f"Training crashed: {e}")
        raise
    finally:
        writer.close()
        shutil.copytree('runs/', '/content/drive/MyDrive/YOUR_PROJECT_FOLDER/runs/', dirs_exist_ok=True)
        print(f"Logs saved. latest={CHECKPOINT_LATEST}  best={CHECKPOINT_BEST}")
        runtime.unassign()


if __name__ == "__main__":
    params = {
        'BOTTLENECK_CHANNELS': BOTTLENECK_CHANNELS,
        'LEARNING_RATE':       LEARNING_RATE,
        'EPOCHS':              EPOCHS,
        'SNR_DB_MIN':          SNR_DB_MIN,
        'SNR_DB_MAX':          SNR_DB_MAX,
    }
    run_training(params, train_loader, val_loader)
