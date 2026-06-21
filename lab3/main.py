import random
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from model import WideResNet
from dataset import get_dataloaders


@dataclass(slots=True, frozen=True)
class TrainConfig:
	data_dir: Path = Path(__file__).resolve().parent / 'data'
	results_dir: Path = Path(__file__).resolve().parent / 'results'
	num_labeled: int = 4000
	batch_size: int = 64
	uratio: int = 7
	total_steps: int = 2**16
	eval_step: int = 1024
	lr: float = 2e-3
	warmup_steps: int = 1024
	weight_decay: float = 5e-4
	threshold: float = 0.95
	lambda_u: float = 1.0
	ema_decay: float = 0.999
	num_workers: int = 4
	seed: int = 0
	use_amp: bool = True


def fixmatch_loss(
	model: nn.Module,
	x_labeled: torch.Tensor,
	y_labeled: torch.Tensor,
	x_unlabeled_weak: torch.Tensor,
	x_unlabeled_strong: torch.Tensor,
	threshold: float = 0.95,
	lambda_u: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
	"""
	Returns: total_loss, loss_x, loss_u, mask_ratio
	"""
	# 合并三类样本进行一次前向传播
	num_labeled = x_labeled.size(0)
	logits_all = model(torch.cat((x_labeled, x_unlabeled_weak, x_unlabeled_strong), dim=0))
	logits_x = logits_all[:num_labeled]
	logits_weak, logits_strong = logits_all[num_labeled:].chunk(2)

	loss_x = F.cross_entropy(logits_x, y_labeled, reduction='mean')

	# 弱增强预测只用于生成伪标签，不直接参与反向传播
	with torch.no_grad():
		probs = torch.softmax(logits_weak, dim=1)
		max_probs, pseudo_labels = probs.max(dim=1)
		mask = (max_probs >= threshold).float()

	loss_u = (F.cross_entropy(logits_strong, pseudo_labels, reduction='none') * mask).mean()

	mask_ratio = mask.mean().item()

	total_loss = loss_x + lambda_u * loss_u
	return total_loss, loss_x, loss_u, mask_ratio


@torch.inference_mode()
def evaluate(model: nn.Module, test_loader, device: torch.device) -> float:
	model.eval()
	correct = 0
	total = 0
	for images, targets in test_loader:
		images, targets = images.to(device), targets.to(device)
		outputs = model(images)
		_, predicted = outputs.max(1)
		correct += (predicted == targets).sum().item()
		total += targets.size(0)
	model.train()
	return correct / total


def train(args: TrainConfig):
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(f'Using device: {device}')

	labeled_loader, unlabeled_loader, test_loader = get_dataloaders(
		root=args.data_dir,
		num_labeled=args.num_labeled,
		batch_size=args.batch_size,
		uratio=args.uratio,
		num_workers=args.num_workers,
	)

	def infinite_loader(loader):
		while True:
			yield from loader

	labeled_iter = infinite_loader(labeled_loader)
	unlabeled_iter = infinite_loader(unlabeled_loader)

	model = WideResNet(depth=28, widen_factor=2, num_classes=10, drop_rate=0.0).to(device)
	ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))

	optimizer = torch.optim.AdamW(
		model.parameters(),
		lr=args.lr,
		weight_decay=args.weight_decay,
	)
	warmup_steps = min(args.warmup_steps, args.total_steps)
	cosine_steps = max(1, args.total_steps - warmup_steps)
	cosine_cycles = 7.0 / 16.0

	def lr_lambda(step: int) -> float:
		if step < warmup_steps:
			return float(step) / float(max(1, warmup_steps))

		progress = min(1.0, float(step - warmup_steps) / float(cosine_steps))
		return max(0.0, math.cos(math.pi * cosine_cycles * progress))

	scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

	results_dir = args.results_dir
	results_dir.mkdir(parents=True, exist_ok=True)
	logger = open(results_dir / f'log_labels{args.num_labeled}.csv', 'w')
	logger.write('step,loss_x,loss_u,mask_ratio,test_acc,lr\n')

	model.train()
	scaler = torch.GradScaler(enabled=args.use_amp)

	for step in range(1, args.total_steps + 1):
		x_labeled, y_labeled = next(labeled_iter)
		x_weak, x_strong = next(unlabeled_iter)

		x_labeled = x_labeled.to(device, non_blocking=True)
		y_labeled = y_labeled.to(device, non_blocking=True)
		x_weak = x_weak.to(device, non_blocking=True)
		x_strong = x_strong.to(device, non_blocking=True)

		with torch.autocast('cuda', enabled=args.use_amp):
			total_loss, loss_x, loss_u, mask_ratio = fixmatch_loss(
				model,
				x_labeled,
				y_labeled,
				x_weak,
				x_strong,
				threshold=args.threshold,
				lambda_u=args.lambda_u,
			)

		optimizer.zero_grad()
		scaler.scale(total_loss).backward()
		scaler.step(optimizer)
		scaler.update()
		scheduler.step()
		ema_model.update_parameters(model)

		if step % args.eval_step == 0:
			test_acc = evaluate(ema_model, test_loader, device)
			lr = scheduler.get_last_lr()[0]
			logger.write(f'{step},{loss_x.item():.6f},{loss_u.item():.6f},{mask_ratio:.6f},{test_acc:.6f},{lr:.6f}\n')
			logger.flush()
			print(
				f'Step {step:>7d}/{args.total_steps} '
				f'loss_x={loss_x.item():.4f} loss_u={loss_u.item():.4f} '
				f'mask={mask_ratio:.3f} acc={test_acc:.4f} lr={lr:.6f}'
			)

	final_acc = evaluate(ema_model, test_loader, device)
	print(f'\nFinal test accuracy: {final_acc:.4f}')

	logger.close()
	torch.save(ema_model.module.state_dict(), results_dir / f'model_labels{args.num_labeled}.pth')


def main():
	args = TrainConfig()

	random.seed(args.seed)
	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	torch.cuda.manual_seed_all(args.seed)

	train(args)


if __name__ == '__main__':
	torch.backends.cudnn.benchmark = True
	torch.backends.cudnn.deterministic = False
	torch.set_float32_matmul_precision('high')
	main()
