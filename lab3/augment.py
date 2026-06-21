import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


def get_weak_transforms(size: int = 32, padding: int = 4) -> A.Compose:
	return A.Compose(
		[
			A.HorizontalFlip(),
			A.PadIfNeeded(min_height=size + 2 * padding, min_width=size + 2 * padding, border_mode=cv2.BORDER_REFLECT),
			A.RandomCrop(size, size),
			A.Normalize(CIFAR10_MEAN, CIFAR10_STD),
			ToTensorV2(),
		]
	)


def get_strong_transforms(size: int = 32, padding: int = 4, rand_n: int = 2, rand_m: int = 10) -> A.Compose:
	magnitude = rand_m / 30.0  # normalized

	rand_augment_pool = A.SomeOf(
		[
			A.Equalize(p=1.0),
			A.Posterize(num_bits=max(1, int(8 - 4 * magnitude)), p=1.0),
			A.Solarize(threshold_range=(1 - magnitude, 1 - magnitude), p=1.0),
			A.ColorJitter(brightness=magnitude * 0.5, contrast=0, saturation=0, hue=0, p=1.0),
			A.ColorJitter(brightness=0, contrast=magnitude * 0.5, saturation=0, hue=0, p=1.0),
			A.ColorJitter(brightness=0, contrast=0, saturation=magnitude * 0.5, hue=0, p=1.0),
			A.Sharpen(alpha=(0.1, 0.1 + magnitude * 0.4), lightness=(1.0, 1.0), p=1.0),
			A.Affine(rotate=(-30 * magnitude, 30 * magnitude), p=1.0),
			A.Affine(shear=(-15 * magnitude, 15 * magnitude), p=1.0),
			A.Affine(translate_percent=(-0.3 * magnitude, 0.3 * magnitude), p=1.0),
			A.InvertImg(p=1.0),
		],
		n=rand_n,
		p=1.0,
	)

	return A.Compose(
		[
			A.HorizontalFlip(p=0.5),
			A.PadIfNeeded(min_height=size + 2 * padding, min_width=size + 2 * padding, border_mode=cv2.BORDER_REFLECT),
			A.RandomCrop(size, size),
			rand_augment_pool,
			A.Normalize(CIFAR10_MEAN, CIFAR10_STD),
			A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(4, int(size * 0.5)), hole_width_range=(4, int(size * 0.5)), fill=0, p=1.0),
			ToTensorV2(),
		]
	)


def get_test_transforms() -> A.Compose:
	return A.Compose(
		[
			A.Normalize(CIFAR10_MEAN, CIFAR10_STD),
			ToTensorV2(),
		]
	)
