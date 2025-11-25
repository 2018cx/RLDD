import torch.nn.functional as F
import torch.nn as nn
from argument import args as sys_args
import torch
import numpy as np
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import torchvision.models as thmodels
from torchvision.models._api import WeightsEnum
from torch.hub import load_state_dict_from_url
from synthesize.models import ConvNet


# use 0 to pad "other three picture"
def pad(input_tensor, target_height, target_width=None):
    if target_width is None:
        target_width = target_height
    vertical_padding = target_height - input_tensor.size(2)
    horizontal_padding = target_width - input_tensor.size(3)

    top_padding = vertical_padding // 2
    bottom_padding = vertical_padding - top_padding
    left_padding = horizontal_padding // 2
    right_padding = horizontal_padding - left_padding

    padded_tensor = F.pad(
        input_tensor, (left_padding, right_padding, top_padding, bottom_padding)
    )

    return padded_tensor


def batched_forward(model, tensor, batch_size):
    total_samples = tensor.size(0)

    all_outputs = []

    model.eval()

    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            batch_data = tensor[i : min(i + batch_size, total_samples)]

            output = model(batch_data)

            all_outputs.append(output)

    final_output = torch.cat(all_outputs, dim=0)

    return final_output


class MultiRandomCrop(torch.nn.Module):
    def __init__(self, num_crop=5, size=224, factor=2):
        super().__init__()
        self.num_crop = num_crop
        self.size = size
        self.factor = factor

    def forward(self, image):
        cropper = transforms.RandomResizedCrop(
            self.size // self.factor,
            ratio=(1, 1),
            antialias=True,
        )
        patches = []
        for _ in range(self.num_crop):
            patches.append(cropper(image))
        return torch.stack(patches, 0)

    def __repr__(self) -> str:
        detail = f"(num_crop={self.num_crop}, size={self.size})"
        return f"{self.__class__.__name__}{detail}"


normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

denormalize = transforms.Compose(
    [
        transforms.Normalize(
            mean=[0.0, 0.0, 0.0], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
        ),
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1.0, 1.0, 1.0]),
    ]
)


def get_state_dict(self, *args, **kwargs):
    kwargs.pop("check_hash")
    return load_state_dict_from_url(self.url, *args, **kwargs)


WeightsEnum.get_state_dict = get_state_dict


def cross_entropy(y_pre, y):
    y_pre = F.softmax(y_pre, dim=1)
    return (-torch.log(y_pre.gather(1, y.view(-1, 1))))[:, 0]

def selector(n, model, images, labels, size, m=3, cls_id=0):
    """
    Multi-round confidence-guided selection over keep_limit real images,
    ensuring each (real image, augmentation) pair is selected at most once.

    Args:
        images: Tensor [mipc, m, 3, 224, 224]
        labels: Tensor [mipc]
    Returns:
        selected_images: [n, 3, 224, 224]
    """
    with torch.no_grad():
        mipc = images.shape[0]
        device = images.device
        s = images.shape  # [mipc, m, 3, H, W]

        keep_limit = int(500 * (0.01 ** (cls_id / 200)))
        keep_limit = min(mipc, keep_limit)
        if keep_limit == 0:
            return torch.empty((0, 3, s[3], s[4]), device=device)

        images = images.cuda().permute(1, 0, 2, 3, 4)  # [m, mipc, 3, H, W]
        images = images[:, :keep_limit]               # [m, keep_limit, 3, H, W]
        labels = labels[:keep_limit].repeat(m).cuda() # [m * keep_limit]

        flat_images = images.reshape(m * keep_limit, s[2], s[3], s[4])
        preds = batched_forward(model, pad(flat_images, size), keep_limit)
        losses = cross_entropy(preds, labels).reshape(m, keep_limit)  # [m, keep_limit]

        min_loss_per_img, _ = losses.min(dim=0)  # [keep_limit]
        selected_img_ids = torch.argsort(min_loss_per_img)

        valid_mask = torch.zeros_like(losses, dtype=torch.bool)
        valid_mask[:, selected_img_ids] = True
        used_mask = torch.zeros_like(losses, dtype=torch.bool)

        selected = []
        selected_pairs = set()  # (img_id, aug_id)

        while len(selected) < n:
            for img_id in selected_img_ids:
                remain_mask = (~used_mask[:, img_id]) & valid_mask[:, img_id]
                if remain_mask.sum() == 0:
                    continue

                remain_aug_ids = remain_mask.nonzero(as_tuple=False).squeeze(1)  # [num_aug]
                remain_losses = losses[remain_aug_ids, img_id]
                best_aug_idx_in_remain = torch.argmin(remain_losses).item()
                best_aug_idx = remain_aug_ids[best_aug_idx_in_remain].item()

                # Check for duplicate
                if (img_id.item(), best_aug_idx) in selected_pairs:
                    continue
                selected_pairs.add((img_id.item(), best_aug_idx))

                used_mask[best_aug_idx, img_id] = True
                selected_img = images[best_aug_idx, img_id]
                selected.append(selected_img)

                if len(selected) == n:
                    break

        selected_images = torch.stack(selected, dim=0).detach()

    torch.cuda.empty_cache()
    return selected_images  # shape: [n, 3, H, W]


def mix_images(input_img, out_size, factor, n):
    s = out_size // factor
    remained = out_size % factor
    k = 0
    mixed_images = torch.zeros(
        (n, 3, out_size, out_size),
        requires_grad=False,
        dtype=torch.float,
    )
    h_loc = 0
    for i in range(factor):
        h_r = s + 1 if i < remained else s
        w_loc = 0
        for j in range(factor):
            w_r = s + 1 if j < remained else s
            img_part = F.interpolate(
                input_img.data[k * n : (k + 1) * n], size=(h_r, w_r)
            )
            mixed_images.data[
                0:n,
                :,
                h_loc : h_loc + h_r,
                w_loc : w_loc + w_r,
            ] = img_part
            w_loc += w_r
            k += 1
        h_loc += h_r
    return mixed_images
