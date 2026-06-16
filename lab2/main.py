from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy

root = Path(__file__).resolve().parent
data_dir = root / 'data'
results_dir = root / 'results' / 'PCA'
results_dir.mkdir(parents=True, exist_ok=True)


def cv2_imread(path: str | Path) -> np.ndarray | None:
	data = np.fromfile(str(path), dtype=np.uint8)
	img = cv2.imdecode(data, cv2.IMREAD_COLOR)
	return img


def cv2_imwrite(path: str | Path, img: np.ndarray) -> bool:
	ext = Path(path).suffix
	result, encoded = cv2.imencode(ext, img)
	if result:
		encoded.tofile(str(path))
	return result


def pca(
	X: np.ndarray,
	k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	mean = np.mean(X, axis=0)
	X = X - mean

	n = X.shape[0]
	cov = (X.T @ X) / (n - 1)

	U, S, _ = np.linalg.svd(cov)

	eigen_values = S[:k].copy()
	eigen_vectors = U[:, :k].copy()

	X_proj = X @ eigen_vectors
	X_recon = X_proj @ eigen_vectors.T + mean

	# 四个返回值分别表示：降维后的数据、重构后的数据、前k个特征值、前k个特征向量
	# 实际只用到重构数据
	return X_proj, X_recon, eigen_values, eigen_vectors


def main() -> None:
	faces_data = scipy.io.loadmat(data_dir / 'faces.mat')
	X = faces_data['X'].astype(np.float64) # (5000, 1024)
	n_samples, n_features = X.shape 
	size = int(np.sqrt(n_features)) # 24

	X_centered = X - np.mean(X, axis=0)
	cov_full = (X_centered.T @ X_centered) / (n_samples - 1)
	U_full, _, _ = np.linalg.svd(cov_full)

	fig, axes = plt.subplots(7, 7, figsize=(9, 9))
	fig.suptitle('Top 49 Eigen Faces', fontsize=14)
	for i in range(49):
		r, c = divmod(i, 7)
		eigenface = U_full[:, i].reshape(size, size, order='F')
		axes[r, c].imshow(eigenface, cmap='gray')
		axes[r, c].axis('off')
	plt.tight_layout()
	fig.savefig(results_dir / 'eigen_faces.jpg', dpi=150, bbox_inches='tight')
	plt.close(fig)

	ks = [10, 50, 100, 150]
	sample_indices = [0, 10, 20, 30, 40]

	for k in ks:
		_, X_recon, _, _ = pca(X, k)

		fig, axes = plt.subplots(2, len(sample_indices) + 1, figsize=(12, 4.5),
							   gridspec_kw={'width_ratios': [0.5] + [1] * len(sample_indices)})
		
		# 左侧标签列
		axes[0, 0].text(0.5, 0.5, 'Original', ha='center', va='center', fontsize=12)
		axes[0, 0].axis('off')
		axes[1, 0].text(0.5, 0.5, f'k={k}', ha='center', va='center', fontsize=12)
		axes[1, 0].axis('off')
		
		# 图像列
		for j, idx in enumerate(sample_indices):
			axes[0, j + 1].imshow(X[idx].reshape(size, size, order='F'), cmap='gray')
			axes[0, j + 1].axis('off')
			axes[1, j + 1].imshow(X_recon[idx].reshape(size, size, order='F'), cmap='gray')
			axes[1, j + 1].axis('off')
		
		plt.tight_layout()
		fig.savefig(results_dir / f'recovered_faces_top_{k}.jpg', dpi=150, bbox_inches='tight')
		plt.close(fig)

	img = cv2_imread(data_dir / 'woman.png')
	assert img is not None
	img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
	h, w, channels = img.shape

	for k in ks:
		img_recon = np.zeros_like(img)

		for ch in range(channels):
			channel = img[:, :, ch]  # (h, w)
			_, ch_recon, _, _ = pca(channel, k)
			img_recon[:, :, ch] = np.clip(ch_recon, 0, 255)

		img_recon = img_recon.astype(np.uint8)
		img_out = cv2.cvtColor(img_recon, cv2.COLOR_RGB2BGR)
		save_path = results_dir / f'recovered_woman_top_{k}.jpg'
		cv2_imwrite(save_path, img_out)


if __name__ == '__main__':
	main()
