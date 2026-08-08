# leaf lesion segmentation plus conformal prediction for the mask itself, not
# just a class label
#
# This file trains a small lesion-segmentation model and then calibrates a
# conformal interval on the predicted mask. The prediction is a diseased
# pixel region rather than a disease label, so the final output is a size
# bound with coverage attached.
#
# The code keeps the implementation fairly small and direct: a handcrafted
# U-Net plus plain convolution-based dilation and erosion for the mask logic.
# The aim is to show the pipeline in one place rather than rely on a bigger
# library stack.

import os
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

torch.manual_seed(0)
random.seed(0)
torch.set_num_threads(1)

DATA_ROOT = "leafseg/data"     # img_scab, img_rust, img_both, img_health, masks_machine_*
IMG_SIZE = 96
ALPHA = 0.10                   # target 90 percent coverage, same as the other projects


# ---------------------------------------------------------------------------
# building the splits
# ---------------------------------------------------------------------------

def build_splits():
    # mixing scab, rust and both together since for this project we dont
    # really care what disease it is, we just want lesion vs no lesion. also
    # throwing in some healthy leaves as negative examples, all zero mask,
    # since a real deployed model would see plenty of healthy leaves too and
    # we want the conformal bound to behave sensibly there as well
    items = []
    for cls in ["scab", "rust", "both"]:
        img_dir = f"{DATA_ROOT}/img_{cls}"
        mask_dir = f"{DATA_ROOT}/masks_machine_{cls}"
        for f in sorted(os.listdir(img_dir)):
            stem = f.split(".")[0]
            mask_path = f"{mask_dir}/{stem}.png"
            if os.path.exists(mask_path):
                items.append((f"{img_dir}/{f}", mask_path, cls))

    health_dir = f"{DATA_ROOT}/img_health"
    health_items = [(f"{health_dir}/{f}", None, "health") for f in sorted(os.listdir(health_dir))]

    random.shuffle(items)
    random.shuffle(health_items)
    health_items = health_items[:150]   # keep this small, its just a sanity check not the main data

    n = len(items)
    n_calib = int(0.15 * n)
    n_test = int(0.15 * n)

    calib = items[:n_calib]
    test = items[n_calib:n_calib + n_test]
    train = items[n_calib + n_test:]

    calib += health_items[:30]
    test += health_items[30:60]
    train += health_items[60:]

    random.shuffle(train)
    random.shuffle(calib)
    random.shuffle(test)
    return {"train": train, "calib": calib, "test": test}


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

class LeafSegDataset(Dataset):
    # each item is image path, mask path (or none), class name. none mask
    # means healthy leaf so we just make an all zero mask for it
    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, mask_path, cls = self.items[idx]
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))

        if mask_path is None:
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        else:
            m = Image.open(mask_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
            mask = (np.array(m) > 0).astype(np.float32)

        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask[:, ::-1].copy()

        img_t = transforms.ToTensor()(img)
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img_t, mask_t


# ---------------------------------------------------------------------------
# model, a small unet, standard encoder decoder with skip connections
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, base=12):
        super().__init__()
        self.enc1 = ConvBlock(3, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)   # raw logits, sigmoid gets applied later where needed


# ---------------------------------------------------------------------------
# loss. plain bce alone doesnt work great here since most pixels on a leaf
# are background not lesion, so a model that predicts nothing everywhere
# still gets an ok bce score without learning anything useful. dice loss
# fixes that by directly rewarding overlap between predicted and true area
# ---------------------------------------------------------------------------

def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def combined_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = dice_loss(logits, targets)
    return bce + dice


def iou_score(pred_mask, true_mask, eps=1e-6):
    inter = (pred_mask * true_mask).sum()
    union = ((pred_mask + true_mask) > 0).sum()
    return (inter + eps) / (union + eps)


def train_model(splits, epochs=16):
    train_dl = DataLoader(LeafSegDataset(splits["train"], augment=True), batch_size=16, shuffle=True)
    test_dl = DataLoader(LeafSegDataset(splits["test"], augment=False), batch_size=16, shuffle=False)

    model = TinyUNet(base=12)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            out = model(x)
            loss = combined_loss(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            n_seen += x.size(0)
        sched.step()
        print(f"epoch {ep+1}/{epochs}  loss={loss_sum/n_seen:.4f}  elapsed={time.time()-t0:.1f}s")

    model.eval()
    ious = []
    with torch.no_grad():
        for x, y in test_dl:
            out = torch.sigmoid(model(x))
            pred = (out > 0.5).float()
            for i in range(x.size(0)):
                ious.append(iou_score(pred[i], y[i]).item())
    print(f"test iou mean: {np.mean(ious):.4f}")
    return model


# ---------------------------------------------------------------------------
# Conformal prediction for a mask
#
# A standard conformal setup gives a prediction set that contains the true
# label with a chosen coverage level. Here the target is the lesion region,
# not a class level. The nonconformity score is the radius needed to grow
# a predicted mask enough to catch the true lesion, measured on the
# calibration set.
#
# The same process can be run in reverse with erosion: shrink the predicted
# mask until it stays inside the true lesion. The two masks give an outer
# and inner severity bound. That is the main object of interest here.
# ---------------------------------------------------------------------------

def disk_kernel(radius):
    if radius == 0:
        return torch.tensor([[1.0]])
    size = 2 * radius + 1
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    center = radius
    dist = ((yy - center) ** 2 + (xx - center) ** 2) ** 0.5
    return (dist <= radius).float()


def dilate(mask, radius):
    if radius == 0:
        return mask.clone()
    k = disk_kernel(radius).view(1, 1, radius * 2 + 1, radius * 2 + 1)
    m = mask.view(1, 1, *mask.shape)
    out = F.conv2d(m, k, padding=radius)
    return (out > 0).float().squeeze()


def erode(mask, radius):
    # erosion is just dilating the background and flipping it back
    inverted = 1 - mask
    dilated_bg = dilate(inverted, radius)
    return 1 - dilated_bg


def smallest_dilation_containing(pred_mask, true_mask, max_radius=48):
    # smallest radius so dilating pred_mask by that much fully contains
    # true_mask. raised this cap after noticing a lower cap of 15 was
    # silently clipping about a fifth of the calibration scores, which
    # quietly made the calibrated quantile wrong (checked this by looking
    # at how many scores were sitting right at the cap)
    for r in range(max_radius + 1):
        dilated = dilate(pred_mask, r)
        missed = ((true_mask == 1) & (dilated == 0)).sum().item()
        if missed == 0:
            return r
    return max_radius


def smallest_erosion_inside(pred_mask, true_mask, max_radius=48):
    for r in range(max_radius + 1):
        eroded = erode(pred_mask, r)
        outside = ((eroded == 1) & (true_mask == 0)).sum().item()
        if outside == 0:
            return r
    return max_radius


def get_preds(model, items):
    dl = DataLoader(LeafSegDataset(items, augment=False), batch_size=16, shuffle=False)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in dl:
            out = torch.sigmoid(model(x))
            pred = (out > 0.5).float()
            for i in range(x.size(0)):
                preds.append(pred[i, 0])
                trues.append(y[i, 0])
    return preds, trues


def run_conformal(model, splits):
    calib_preds, calib_trues = get_preds(model, splits["calib"])
    test_preds, test_trues = get_preds(model, splits["test"])

    print("computing dilation and erosion scores on the calibration set, this loop is slow on cpu")
    dilation_scores = np.array([smallest_dilation_containing(p, t)
                                 for p, t in zip(calib_preds, calib_trues)])
    erosion_scores = np.array([smallest_erosion_inside(p, t)
                                for p, t in zip(calib_preds, calib_trues)])

    n = len(dilation_scores)
    q_level = np.ceil((n + 1) * (1 - ALPHA)) / n
    qhat_outer = int(np.quantile(dilation_scores, q_level, method="higher"))
    qhat_inner = int(np.quantile(erosion_scores, q_level, method="higher"))
    print(f"calibrated outer dilation radius: {qhat_outer} pixels")
    print(f"calibrated inner erosion radius: {qhat_inner} pixels")

    covered_outer, covered_inner = [], []
    outer_areas, inner_areas, true_areas = [], [], []
    total_pixels = IMG_SIZE * IMG_SIZE

    for p, t in zip(test_preds, test_trues):
        outer = dilate(p, qhat_outer)
        inner = erode(p, qhat_inner)

        missed = ((t == 1) & (outer == 0)).sum().item()
        covered_outer.append(missed == 0)

        outside = ((inner == 1) & (t == 0)).sum().item()
        covered_inner.append(outside == 0)

        outer_areas.append(outer.sum().item() / total_pixels)
        inner_areas.append(inner.sum().item() / total_pixels)
        true_areas.append(t.sum().item() / total_pixels)

    outer_cov = np.mean(covered_outer)
    inner_cov = np.mean(covered_inner)
    both_cov = np.mean([a and b for a, b in zip(covered_outer, covered_inner)])
    width = np.mean(np.array(outer_areas) - np.array(inner_areas))

    print(f"outer coverage (true region fits inside outer bound): {outer_cov:.3f}")
    print(f"inner coverage (inner bound fits inside true region): {inner_cov:.3f}")
    print(f"both bounds valid together (this is the actual severity interval): {both_cov:.3f}")
    print(f"average severity interval width, fraction of leaf area: {width:.4f}")
    print(f"average true lesion area, fraction of leaf area: {np.mean(true_areas):.4f}")

    return {
        "qhat_outer": qhat_outer, "qhat_inner": qhat_inner,
        "outer_cov": outer_cov, "inner_cov": inner_cov, "both_cov": both_cov,
        "width": width, "true_area": np.mean(true_areas),
    }



# ---------------------------------------------------------------------------
# Part two, the comparison
#
# This section swaps the encoder out for a small transformer-style vision
# model and keeps the same splits, loss, training budget, and conformal
# calibration logic. The comparison is meant to be fair.
#
# The question is whether attention's global mixing helps on scattered lesions
# enough to make up for the lack of the local bias that CNNs bring in. The
# dataset is small, so the comparison is a practical one rather than a
# paper-only story.
# ---------------------------------------------------------------------------

def patchify(img, patch):
    # chop the image into fixed size squares and flatten each one into a
    # vector, same shape of input a transformer would get for a sequence of
    # words, just patches of an image instead of tokens of text
    B, C, H, W = img.shape
    x = img.unfold(2, patch, patch).unfold(3, patch, patch)
    x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
    nph, npw = x.shape[1], x.shape[2]
    x = x.view(B, nph * npw, C * patch * patch)
    return x, nph, npw


class Attention(nn.Module):
    # self attention written out by hand instead of nn.MultiheadAttention.
    # each patch makes a query (what am i looking for), a key (what do i
    # contain) and a value (what do i actually contribute). the attention
    # weight between patch i and patch j is the dot product of query i and
    # key j, basically a similarity score in a learned space.
    #
    # those scores get divided by sqrt(head_dim) before the softmax. reason
    # for that, the dot product of two random vectors with unit variance
    # entries has a variance that grows with the dimension of the vectors.
    # bigger head_dim means bigger raw scores, which pushes softmax into a
    # region where one score dominates and the gradient basically vanishes
    # everywhere else. dividing by sqrt(head_dim) cancels that growth so the
    # scores stay in a sane range no matter how big the vectors are. this is
    # literally the scaled part of scaled dot product attention from the
    # original transformer paper
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    # standard pre norm block, attention then a small mlp, both wrapped in a
    # residual connection. the residuals matter a lot, without them a stack
    # of these is genuinely hard to train, gradients have to flow through
    # every softmax in the stack otherwise
    def __init__(self, dim, heads, mlp_hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViTSeg(nn.Module):
    def __init__(self, img_size=IMG_SIZE, patch=8, dim=128, depth=4, heads=4, mlp_hidden=256):
        super().__init__()
        self.patch = patch
        self.nph = img_size // patch
        num_patches = self.nph * self.nph
        self.embed = nn.Linear(3 * patch * patch, dim)
        # learned positional embedding, tells the model where each patch
        # came from, without this attention treats the input as an unordered
        # bag of patches with no notion of position at all
        self.pos = nn.Parameter(torch.zeros(1, num_patches, dim))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, mlp_hidden) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        # decoder is just upsampling convs, nothing special, the comparison
        # here is about the encoder not the decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, 64, 2, stride=2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, img):
        x, nph, npw = patchify(img, self.patch)
        x = self.embed(x) + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        B, N, D = x.shape
        x = x.transpose(1, 2).reshape(B, D, nph, npw)
        return self.decoder(x)


def train_vit(splits, epochs=16):
    train_dl = DataLoader(LeafSegDataset(splits["train"], augment=True), batch_size=16, shuffle=True)
    test_dl = DataLoader(LeafSegDataset(splits["test"], augment=False), batch_size=16, shuffle=False)

    model = TinyViTSeg()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y in train_dl:
            opt.zero_grad()
            out = model(x)
            loss = combined_loss(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            n_seen += x.size(0)
        sched.step()
        print(f"epoch {ep+1}/{epochs}  loss={loss_sum/n_seen:.4f}  elapsed={time.time()-t0:.1f}s")

    model.eval()
    ious = []
    with torch.no_grad():
        for x, y in test_dl:
            out = torch.sigmoid(model(x))
            pred = (out > 0.5).float()
            for i in range(x.size(0)):
                ious.append(iou_score(pred[i], y[i]).item())
    print(f"test iou mean: {np.mean(ious):.4f}")
    return model


def evaluate_with_breakdown(model, splits, name, max_radius=80):
    # runs the same conformal calibration on whichever model you give it,
    # and breaks the result down by lesion type. scab is mostly one blob,
    # rust and both tend to be scattered spots, which is exactly the case
    # the attention hypothesis is supposed to help with
    def get_preds(items):
        dl = DataLoader(LeafSegDataset(items, augment=False), batch_size=16, shuffle=False)
        preds, trues = [], []
        model.eval()
        with torch.no_grad():
            for x, y in dl:
                out = torch.sigmoid(model(x))
                pred = (out > 0.5).float()
                for i in range(x.size(0)):
                    preds.append(pred[i, 0])
                    trues.append(y[i, 0])
        return preds, trues

    calib_preds, calib_trues = get_preds(splits["calib"])
    test_preds, test_trues = get_preds(splits["test"])
    test_classes = [c for _, _, c in splits["test"]]

    dilation_scores = np.array([smallest_dilation_containing(p, t, max_radius)
                                 for p, t in zip(calib_preds, calib_trues)])
    erosion_scores = np.array([smallest_erosion_inside(p, t, max_radius)
                                for p, t in zip(calib_preds, calib_trues)])

    # worth flagging rather than hiding, a completely empty predicted mask
    # can never contain a real lesion no matter how much you dilate it, so
    # a model that sometimes predicts nothing has a genuinely unfixable
    # nonconformity score for those cases, not just a large one. checked
    # this by counting empty predictions directly rather than assuming
    n_empty_but_true_nonempty = sum(
        1 for p, t in zip(calib_preds, calib_trues) if p.sum().item() == 0 and t.sum().item() > 0
    )
    if n_empty_but_true_nonempty > 0:
        print(f"warning: {n_empty_but_true_nonempty} calibration images have an empty "
              f"predicted mask but a real lesion, no dilation radius can fix these, "
              f"their true nonconformity score is infinite not just large")

    n = len(dilation_scores)
    q_level = np.ceil((n + 1) * (1 - ALPHA)) / n
    qhat_outer = int(np.quantile(dilation_scores, q_level, method="higher"))
    qhat_inner = int(np.quantile(erosion_scores, q_level, method="higher"))

    total_pixels = IMG_SIZE * IMG_SIZE
    rows = []
    for p, t, cls in zip(test_preds, test_trues, test_classes):
        outer = dilate(p, qhat_outer)
        inner = erode(p, qhat_inner)
        missed = ((t == 1) & (outer == 0)).sum().item()
        outside = ((inner == 1) & (t == 0)).sum().item()
        rows.append({
            "cls": cls, "outer_ok": missed == 0, "inner_ok": outside == 0,
            "outer_area": outer.sum().item() / total_pixels,
            "inner_area": inner.sum().item() / total_pixels,
        })

    print(f"\n=== {name} ===")
    print(f"calibrated outer radius: {qhat_outer}  inner radius: {qhat_inner}")
    print(f"outer coverage: {np.mean([r['outer_ok'] for r in rows]):.3f}")
    print(f"avg interval width: {np.mean([r['outer_area']-r['inner_area'] for r in rows]):.4f}")
    for cls in ["scab", "rust", "both", "health"]:
        cls_rows = [r for r in rows if r["cls"] == cls]
        if not cls_rows:
            continue
        cov = np.mean([r["outer_ok"] for r in cls_rows])
        w = np.mean([r["outer_area"] - r["inner_area"] for r in cls_rows])
        print(f"  {cls:8s} n={len(cls_rows):3d}  coverage={cov:.3f}  width={w:.4f}")


def run_full_comparison():
    splits = build_splits()
    unet = train_model(splits, epochs=16)
    evaluate_with_breakdown(unet, splits, "unet (cnn, local receptive field)")

    vit = train_vit(splits, epochs=16)
    evaluate_with_breakdown(vit, splits, "vit (attention, global receptive field, no locality bias)")


if __name__ == "__main__":
    run_full_comparison()
