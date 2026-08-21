import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIZE = 224


class PadToSquare(v2.Transform):
    def transform(self, inpt, params):
        h, w = inpt.shape[-2:]
        d = abs(h - w)
        if d == 0:
            return inpt
        a, b = d // 2, d - d // 2
        pad = [a, 0, b, 0] if w < h else [0, a, 0, b]
        return functional.pad(inpt, pad, padding_mode="reflect")


class RandomRotationReflect(v2.Transform):
    def __init__(self, margin=0.35, interpolation=InterpolationMode.BILINEAR):
        super().__init__()
        self.margin = margin
        self.interpolation = interpolation

    def make_params(self, flat_inputs):
        return {"angle": float(torch.empty(()).uniform_(0.0, 360.0))}

    def transform(self, inpt, params):
        h, w = inpt.shape[-2:]
        mh, mw = int(h * self.margin), int(w * self.margin)
        x = functional.pad(inpt, [mw, mh, mw, mh], padding_mode="reflect")
        x = functional.rotate(x, params["angle"], interpolation=self.interpolation)
        return functional.center_crop(x, [h, w])


class RandomDihedral(v2.Transform):
    def make_params(self, flat_inputs):
        return {"k": int(torch.randint(0, 4, ())), "flip": bool(torch.rand(()) < 0.5)}

    def transform(self, inpt, params):
        out = torch.rot90(inpt, params["k"], dims=(-2, -1))
        return functional.horizontal_flip(out) if params["flip"] else out


def denormalize(x):
    mean = torch.tensor(IMAGENET_MEAN).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(-1, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1)


def train_transform(size=SIZE, jitter=True, rotation="full"):
    t = [
        v2.ToImage(),
        v2.Grayscale(num_output_channels=3),
        PadToSquare(),
        RandomRotationReflect() if rotation == "full" else RandomDihedral(),
        v2.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            shear=0,
            interpolation=InterpolationMode.BILINEAR,
        ),
        v2.Resize(size, interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(size),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if jitter:
        t.append(v2.ColorJitter(brightness=0.20, contrast=0.20, saturation=0, hue=0))
    t += [
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        v2.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0),
    ]
    return v2.Compose(t)


def test_transform(size=SIZE):
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Grayscale(num_output_channels=3),
            PadToSquare(),
            v2.Resize(size, interpolation=InterpolationMode.BICUBIC, antialias=True),
            v2.CenterCrop(size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
