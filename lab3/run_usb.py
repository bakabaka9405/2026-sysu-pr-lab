import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
import numpy as np
import torch

# Workaround for protobuf/aim compatibility issue
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')

from semilearn import get_algorithm, get_config, get_net_builder
from semilearn.core.hooks import Hook

DATA_DIR = Path(__file__).resolve().parent / 'data'
RESULTS_DIR = Path(__file__).resolve().parent / 'results'


@dataclass(slots=True)
class EvalLogHook(Hook):
	"""在 SemiLearn 完成定期评估后，将指标导出到文件"""

	path: Path
	_file: TextIO | None = None

	def before_run(self, algorithm):
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self._file = open(self.path, 'w')
		self._file.write('step,loss_x,loss_u,mask_ratio,test_acc,lr\n')

	def after_train_step(self, algorithm):
		if not (self.every_n_iters(algorithm, algorithm.num_eval_iter) or self.is_last_iter(algorithm)):
			return

		if self._file is None:
			return

		log_dict = algorithm.log_dict
		self._file.write(
			f'{algorithm.it + 1},'
			f'{log_dict["train/sup_loss"]:.6f},'
			f'{log_dict["train/unsup_loss"]:.6f},'
			f'{log_dict["train/util_ratio"]:.6f},'
			f'{log_dict["eval/top-1-acc"]:.6f},'
			f'{log_dict["lr"]:.6f}\n'
		)
		self._file.flush()

	def after_run(self, algorithm):
		if self._file is None:
			return

		self._file.close()
		self._file = None


def main():
	num_labeled = 250
	seed = 0

	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.benchmark = True
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	save_dir = str(RESULTS_DIR / 'usb')

	config = get_config(
		{
			# algorithm
			'algorithm': 'fixmatch',
			'net': 'wrn_28_2',
			'use_pretrain': False,
			'pretrain_path': '',
			# optimization
			'epoch': 1,
			'num_train_iter': 2**16,
			'num_eval_iter': 1024,
			'num_log_iter': 1024,
			'num_warmup_iter': 1024,
			'optim': 'AdamW',
			'lr': 2e-3,
			'weight_decay': 5e-4,
			'layer_decay': 1.0,
			'batch_size': 64,
			'eval_batch_size': 256,
			'uratio': 7,
			'ema_m': 0.999,
			'ulb_loss_ratio': 1.0,
			'amp': True,
			'clip_grad': 0,
			# dataset
			'dataset': 'cifar10',
			'num_labels': num_labeled,
			'num_classes': 10,
			'img_size': 32,
			'crop_ratio': 0.875,
			'data_dir': str(DATA_DIR),
			'include_lb_to_ulb': True,
			# algorithm-specific (FixMatch)
			'hard_label': True,
			'T': 0.5,
			'p_cutoff': 0.95,
			'use_cat': True,
			# training
			'save_dir': save_dir,
			'save_name': f'fixmatch_cifar10_{num_labeled}',
			'resume': False,
			# distributed
			'world_size': 1,
			'rank': 0,
			'distributed': False,
			'gpu': 0,
			'seed': seed,
			'num_workers': 4,
		}
	)

	net_builder = get_net_builder(config.net, from_name=False)
	algorithm = get_algorithm(config, net_builder, tb_log=None, logger=None)
	algorithm.register_hook(
		EvalLogHook(RESULTS_DIR / 'usb' / f'log_labels{num_labeled}.csv'),
		name='EvalLogHook',
		priority='LOW',
	)

	algorithm.model = algorithm.model.to(device)
	algorithm.ema_model = algorithm.ema_model.to(device)

	algorithm.train()


if __name__ == '__main__':
	main()
