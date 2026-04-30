import cv2
import numpy as np

from keypoints import harris
from util import cv2_imread, cv2_imwrite, image_dir, results_dir


def extract_hog(
	gray: np.ndarray,
	keypoints: list[tuple[int, int]],
	hog: cv2.HOGDescriptor,
	half: int,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
	desc_list: list[np.ndarray] = []
	kp_list: list[cv2.KeyPoint] = []
	for py, px in keypoints:
		if not (half <= py < gray.shape[0] - half and half <= px < gray.shape[1] - half):
			continue
		patch = gray[py - half : py + half, px - half : px + half]
		desc = np.array(hog.compute(patch)).flatten()
		desc_list.append(desc)
		kp_list.append(cv2.KeyPoint(float(px), float(py), 16))
	return kp_list, np.array(desc_list, dtype=np.float32)


def main() -> None:
	img1 = cv2_imread(image_dir / 'uttower1.jpg')
	img2 = cv2_imread(image_dir / 'uttower2.jpg')
	assert img1 is not None and img2 is not None

	kp1, _ = harris(img1)
	kp2, _ = harris(img2)

	gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
	gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

	cv_kp1 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp1]
	cv_kp2 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp2]

	bf = cv2.BFMatcher(cv2.NORM_L2)

	sift = cv2.SIFT_create()  # type: ignore[attr-defined]
	sift_kp1, sift_desc1 = sift.compute(gray1, cv_kp1)
	sift_kp2, sift_desc2 = sift.compute(gray2, cv_kp2)

	sift_raw = bf.knnMatch(sift_desc1, sift_desc2, k=2)
	sift_matches = [m for m, n in sift_raw if m.distance < 0.75 * n.distance]

	sift_result = cv2.drawMatches(
		img1,
		sift_kp1,
		img2,
		sift_kp2,
		sift_matches,
		None,  # type: ignore[arg-type]
		matchColor=(0, 255, 0),
		singlePointColor=(0, 0, 0),
		flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
	)
	cv2.putText(
		sift_result,
		f'SIFT Matches: {len(sift_matches)} pairs',
		(10, 30),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.8,
		(0, 255, 0),
		2,
	)

	hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
	hog_kp1, hog_desc1 = extract_hog(gray1, kp1, hog, 16)
	hog_kp2, hog_desc2 = extract_hog(gray2, kp2, hog, 16)

	hog_raw = bf.knnMatch(hog_desc1, hog_desc2, k=2)
	hog_matches = [m for m, n in hog_raw if m.distance < 0.75 * n.distance]

	hog_result = cv2.drawMatches(
		img1,
		hog_kp1,
		img2,
		hog_kp2,
		hog_matches,
		None,  # type: ignore[arg-type]
		matchColor=(0, 0, 255),
		singlePointColor=(0, 0, 0),
		flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
	)
	cv2.putText(
		hog_result,
		f'HOG Matches: {len(hog_matches)} pairs',
		(10, 30),
		cv2.FONT_HERSHEY_SIMPLEX,
		0.8,
		(0, 0, 255),
		2,
	)

	combined = np.vstack([sift_result, hog_result])
	cv2_imwrite(results_dir / 'uttower_match.png', combined)

	print(f'SIFT matches: {len(sift_matches)}')
	print(f'HOG  matches: {len(hog_matches)}')


if __name__ == '__main__':
	main()
