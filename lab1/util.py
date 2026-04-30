from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parent
image_dir = root / 'images' / '1'
results_dir = root / 'results' / '1'
results_dir.mkdir(parents=True, exist_ok=True)


def cv2_imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
	data = np.fromfile(path, dtype=np.uint8)
	img = cv2.imdecode(data, flags)
	return img


def cv2_imwrite(path: str | Path, img: np.ndarray) -> bool:
	ext = Path(path).suffix
	result, data = cv2.imencode(ext, img)
	if result:
		data.tofile(path)
	return result


def estimate_affine(
	src_kps: list[cv2.KeyPoint],
	dst_kps: list[cv2.KeyPoint],
	matches: list[cv2.DMatch],
	ransac_thresh: float = 5.0,
) -> tuple[np.ndarray, int, int]:
	if len(matches) < 4:
		return np.eye(2, 3, dtype=np.float32), 0, 0

	src_pts = np.zeros((len(matches), 2), dtype=np.float32)
	dst_pts = np.zeros((len(matches), 2), dtype=np.float32)

	for i, m in enumerate(matches):
		px_s, py_s = src_kps[m.queryIdx].pt
		src_pts[i] = [px_s, py_s]
		px_d, py_d = dst_kps[m.trainIdx].pt
		dst_pts[i] = [px_d, py_d]

	M, inliers = cv2.estimateAffine2D(
		src_pts,
		dst_pts,
		method=cv2.RANSAC,
		ransacReprojThreshold=ransac_thresh,
		maxIters=2000,
		confidence=0.99,
	)

	if M is None:
		return np.eye(2, 3, dtype=np.float32), 0, len(matches)

	inlier_count: int = int(inliers.sum())
	return M, inlier_count, len(matches)


def compose_affine_matrices(matrices: list[np.ndarray]) -> np.ndarray:
	H: np.ndarray = np.eye(3, dtype=np.float64)

	for M in matrices:
		N = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
		H = H @ N

	return H[:2].astype(np.float32)


def blend(canvas: np.ndarray, warped: np.ndarray) -> np.ndarray:
	mask_canvas = canvas.sum(axis=2) > 0
	mask_warped = warped.sum(axis=2) > 0

	result = canvas.copy()

	warped_only = mask_warped & ~mask_canvas
	result[warped_only] = warped[warped_only]

	overlap = mask_warped & mask_canvas
	if not np.any(overlap):
		return result

	dist_canvas = cv2.distanceTransform(mask_canvas.astype(np.uint8), cv2.DIST_L2, 3)
	dist_warped = cv2.distanceTransform(mask_warped.astype(np.uint8), cv2.DIST_L2, 3)
	weight_sum = dist_canvas + dist_warped

	canvas_weight = np.zeros_like(dist_canvas, dtype=np.float32)
	canvas_weight[overlap] = dist_canvas[overlap] / weight_sum[overlap]
	warped_weight = 1.0 - canvas_weight

	result[overlap] = (
		canvas[overlap].astype(np.float32) * canvas_weight[overlap, None] + warped[overlap].astype(np.float32) * warped_weight[overlap, None]
	).astype(np.uint8)
	return result


def stitch_pair(
	src: np.ndarray,
	dst: np.ndarray,
	M: np.ndarray,
) -> np.ndarray:
	h_src, w_src = src.shape[:2]
	h_dst, w_dst = dst.shape[:2]

	M_64 = M.astype(np.float64)

	corners_src = np.array(
		[
			[0, 0, 1],
			[w_src, 0, 1],
			[w_src, h_src, 1],
			[0, h_src, 1],
		],
		dtype=np.float64,
	)

	warped_corners = (M_64 @ corners_src.T).T

	corners_dst = np.array(
		[
			[0, 0],
			[w_dst, 0],
			[w_dst, h_dst],
			[0, h_dst],
		],
		dtype=np.float64,
	)

	all_corners = np.vstack([warped_corners, corners_dst])

	x_min = int(np.floor(all_corners[:, 0].min()))
	y_min = int(np.floor(all_corners[:, 1].min()))
	x_max = int(np.ceil(all_corners[:, 0].max()))
	y_max = int(np.ceil(all_corners[:, 1].max()))

	canvas_w = x_max - x_min
	canvas_h = y_max - y_min

	M_canvas = M_64.copy()
	M_canvas[0, 2] -= x_min
	M_canvas[1, 2] -= y_min

	warped = cv2.warpAffine(src, M_canvas, (canvas_w, canvas_h))

	canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
	dst_x_start = -x_min
	dst_y_start = -y_min
	canvas[dst_y_start : dst_y_start + h_dst, dst_x_start : dst_x_start + w_dst] = dst

	return blend(canvas, warped)


def stitch_sequential(
	images: list[np.ndarray],
	cum_Ms: list[np.ndarray],
) -> np.ndarray:
	n = len(images)

	all_corners_list: list[np.ndarray] = []

	h0, w0 = images[0].shape[:2]
	all_corners_list.append(
		np.array(
			[
				[0, 0],
				[w0, 0],
				[w0, h0],
				[0, h0],
			],
			dtype=np.float64,
		)
	)

	for i in range(1, n):
		M = cum_Ms[i]
		if M is None:
			continue
		h, w = images[i].shape[:2]
		M_64 = M.astype(np.float64)

		corners = np.array(
			[
				[0, 0, 1],
				[w, 0, 1],
				[w, h, 1],
				[0, h, 1],
			],
			dtype=np.float64,
		)

		warped = (M_64 @ corners.T).T
		all_corners_list.append(warped)

	all_corners = np.vstack(all_corners_list)

	x_min = int(np.floor(all_corners[:, 0].min()))
	y_min = int(np.floor(all_corners[:, 1].min()))
	x_max = int(np.ceil(all_corners[:, 0].max()))
	y_max = int(np.ceil(all_corners[:, 1].max()))

	canvas_w = x_max - x_min
	canvas_h = y_max - y_min

	canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

	canvas[-y_min : -y_min + h0, -x_min : -x_min + w0] = images[0]

	for i in range(1, n):
		M = cum_Ms[i]
		if M is None:
			continue

		M_64 = M.astype(np.float64)

		M_canvas = M_64.copy()
		M_canvas[0, 2] -= x_min
		M_canvas[1, 2] -= y_min

		warped = cv2.warpAffine(images[i], M_canvas, (canvas_w, canvas_h))

		canvas = blend(canvas, warped)

	return canvas
