from pathlib import Path
import numpy as np
import torch
from timm.data.loader import MultiEpochsDataLoader
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from augment import get_weak_transforms, get_strong_transforms, get_test_transforms
import albumentations as A


class CIFAR10Labeled(Dataset):
	def __init__(self, root: str | Path, indices: np.ndarray, transform: A.Compose | None = None):
		base = CIFAR10(root, train=True, download=True)
		self.data = base.data[indices]
		self.labels = np.array(base.targets)[indices]
		self.transform = transform

	def __len__(self) -> int:
		return len(self.data)

	def __getitem__(self, idx: int):
		img = self.data[idx]
		label = int(self.labels[idx])
		if self.transform is not None:
			img = self.transform(image=img)['image']
		return img, label


class CIFAR10Unlabeled(Dataset):
	def __init__(self, root: str | Path, weak_transform: A.Compose | None = None, strong_transform: A.Compose | None = None):
		base = CIFAR10(root, train=True, download=True)
		self.data = base.data
		self.weak_transform = weak_transform
		self.strong_transform = strong_transform

	def __len__(self) -> int:
		return len(self.data)

	def __getitem__(self, idx: int):
		img = self.data[idx]
		weak = self.weak_transform(image=img)['image'] if self.weak_transform else img
		strong = self.strong_transform(image=img)['image'] if self.strong_transform else img
		return weak, strong


class CIFAR10Test(Dataset):
	def __init__(self, root: str | Path, transform: A.Compose | None = None):
		base = CIFAR10(root, train=False, download=True)
		self.data = torch.stack([transform(image=img)['image'] for img in base.data]) if transform is not None else base.data
		self.targets = base.targets

	def __len__(self) -> int:
		return len(self.data)

	def __getitem__(self, idx: int):
		return self.data[idx], self.targets[idx]


def get_dataloaders(
	root: str | Path,
	num_labeled: int,
	batch_size: int = 64,
	uratio: int = 7,
	num_workers: int = 4,
) -> tuple[MultiEpochsDataLoader, MultiEpochsDataLoader, MultiEpochsDataLoader]:
	base = CIFAR10(root, train=True, download=True)
	labels = np.array(base.targets)
	unique_labels = np.unique(labels)
	label_count = num_labeled // len(unique_labels)
	labeled_idx = np.concatenate([
		np.random.choice(np.flatnonzero(labels == label), label_count, replace=False)
		for label in unique_labels
	])

	weak_transforms = get_weak_transforms()
	strong_transforms = get_strong_transforms()
	test_transforms = get_test_transforms()

	labeled_dataset = CIFAR10Labeled(root, labeled_idx, transform=weak_transforms)
	unlabeled_dataset = CIFAR10Unlabeled(root, weak_transform=weak_transforms, strong_transform=strong_transforms)
	test_dataset = CIFAR10Test(root, transform=test_transforms)

	labeled_loader = MultiEpochsDataLoader(
		labeled_dataset,
		batch_size=batch_size,
		shuffle=True,
		num_workers=num_workers,
		drop_last=False,
		pin_memory=True,
	)
	unlabeled_loader = MultiEpochsDataLoader(
		unlabeled_dataset,
		batch_size=batch_size * uratio,
		shuffle=True,
		num_workers=num_workers,
		drop_last=True,
		pin_memory=True,
	)
	test_loader = MultiEpochsDataLoader(
		test_dataset,
		batch_size=256,
		shuffle=False,
		num_workers=1,
		pin_memory=True,
	)

	return labeled_loader, unlabeled_loader, test_loader
