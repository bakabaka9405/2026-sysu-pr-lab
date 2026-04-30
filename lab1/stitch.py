import cv2
import numpy as np

from keypoints import harris
from match import extract_hog
from util import (
	compose_affine_matrices,
	cv2_imread,
	cv2_imwrite,
	estimate_affine,
	stitch_pair,
	stitch_sequential,
	image_dir,
	results_dir,
)


def run_uttower() -> None:
	img2 = cv2_imread(image_dir / 'uttower1.jpg')
	img3 = cv2_imread(image_dir / 'uttower2.jpg')
	assert img2 is not None and img3 is not None

	gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
	gray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)

	kp2_px, _ = harris(img2)
	kp3_px, _ = harris(img3)
	cv_kp2 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp2_px]
	cv_kp3 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp3_px]

	bf = cv2.BFMatcher(cv2.NORM_L2)

	sift = cv2.SIFT_create()  # type: ignore[attr-defined]
	_, sift_desc2 = sift.compute(gray2, cv_kp2)
	_, sift_desc3 = sift.compute(gray3, cv_kp3)

	sift_raw = bf.knnMatch(sift_desc2, sift_desc3, k=2)
	sift_matches = [m for m, n in sift_raw if m.distance < 0.75 * n.distance]

	M_sift, sift_inliers, sift_total = estimate_affine(
		cv_kp2,
		cv_kp3,
		sift_matches,
	)
	sift_result = stitch_pair(img2, img3, M_sift)
	cv2_imwrite(results_dir / 'uttower_stitching_sift.png', sift_result)

	hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
	hog_kp2, hog_desc2 = extract_hog(gray2, kp2_px, hog, half=16)
	hog_kp3, hog_desc3 = extract_hog(gray3, kp3_px, hog, half=16)

	hog_raw = bf.knnMatch(hog_desc2, hog_desc3, k=2)
	hog_matches = [m for m, n in hog_raw if m.distance < 0.75 * n.distance]

	M_hog, hog_inliers, hog_total = estimate_affine(
		hog_kp2,
		hog_kp3,
		hog_matches,
	)
	hog_result = stitch_pair(img2, img3, M_hog)
	cv2_imwrite(results_dir / 'uttower_stitching_hog.png', hog_result)

	print(f'SIFT  {sift_inliers}/{sift_total} ({sift_inliers / sift_total:.1%})  |  HOG  {hog_inliers}/{hog_total} ({hog_inliers / hog_total:.1%})')


def run_yosemite() -> None:
	images = [cv2_imread(image_dir / f'yosemite{i}.jpg') for i in range(1, 5)]
	grays: list[np.ndarray] = []
	all_kps: list[list[tuple[int, int]]] = []

	for img in images:
		assert img is not None
		grays.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
		kps, _ = harris(img)  # type: ignore[reportArgumentType]
		all_kps.append(kps)

	cv_kps_list: list[list[cv2.KeyPoint]] = []
	for kps in all_kps:
		cv_kps = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kps]
		cv_kps_list.append(cv_kps)

	sift = cv2.SIFT_create()  # type: ignore[attr-defined]
	all_sift_kps: list[list[cv2.KeyPoint]] = []
	all_sift_descs: list[np.ndarray] = []
	for i, gray in enumerate(grays):
		skp, sdesc = sift.compute(gray, cv_kps_list[i])
		all_sift_kps.append(skp)
		all_sift_descs.append(sdesc)

	bf = cv2.BFMatcher(cv2.NORM_L2)
	pair_matches: list[list[cv2.DMatch]] = []
	for i in range(3):
		raw = bf.knnMatch(all_sift_descs[i], all_sift_descs[i + 1], k=2)
		good = [m for m, n in raw if m.distance < 0.75 * n.distance]
		pair_matches.append(good)

	pair_Ms: list[np.ndarray] = []
	for i in range(3):
		M, inliers, total = estimate_affine(
			all_sift_kps[i],
			all_sift_kps[i + 1],
			pair_matches[i],
		)
		pair_Ms.append(M)
		print(f'Pair {i + 1}↔{i + 2}: {inliers}/{total} inliers (SIFT)')

	cum_Ms: list[np.ndarray] = [np.eye(2, 3, dtype=np.float32)]
	cum_M = np.eye(2, 3, dtype=np.float32)
	for i in range(3):
		M_inv = cv2.invertAffineTransform(pair_Ms[i])
		cum_M = compose_affine_matrices([cum_M, M_inv])
		cum_Ms.append(cum_M)

	result = stitch_sequential(images, cum_Ms)  # type: ignore[reportArgumentType]
	cv2_imwrite(results_dir / 'yosemite_stitching.png', result)


if __name__ == '__main__':
	run_uttower()
	run_yosemite()
