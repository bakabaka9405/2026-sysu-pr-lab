import cv2
from util import cv2_imread, cv2_imwrite, image_dir, results_dir
import numpy as np


def harris(img: np.ndarray, k=0.04, threshold=0.01):
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	gray = gray.astype(np.float32) / 255.0
	Ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
	Iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
	Ixx = Ix**2
	Iyy = Iy**2
	Ixy = Ix * Iy
	Sxx = cv2.GaussianBlur(Ixx, (5, 5), 0)
	Syy = cv2.GaussianBlur(Iyy, (5, 5), 0)
	Sxy = cv2.GaussianBlur(Ixy, (5, 5), 0)
	detM = Sxx * Syy - Sxy**2
	traceM = Sxx + Syy
	R = detM - k * traceM**2
	R_dilated = cv2.dilate(R, np.ones((3, 3), dtype=np.uint8))
	py, px = np.where((R == R_dilated) & (R > threshold * R.max()))
	return [(i, j) for i, j in zip(py, px)], R


def main() -> None:
	img1 = cv2_imread(image_dir / 'sudoku.png')
	img2 = cv2_imread(image_dir / 'uttower1.jpg')
	img3 = cv2_imread(image_dir / 'uttower2.jpg')
	assert img1 is not None and img2 is not None and img3 is not None

	kp1, _ = harris(img1)
	kp2, _ = harris(img2)
	kp3, _ = harris(img3)

	for py, px in kp1:
		cv2.circle(img1, (px, py), 2, (0, 255, 0), -1)
	for py, px in kp2:
		cv2.circle(img2, (px, py), 2, (0, 255, 0), -1)
	for py, px in kp3:
		cv2.circle(img3, (px, py), 2, (0, 255, 0), -1)

	cv2_imwrite(results_dir / 'sudoku_keypoints.png', img1)
	cv2_imwrite(results_dir / 'uttower1_keypoints.jpg', img2)
	cv2_imwrite(results_dir / 'uttower2_keypoints.jpg', img3)


if __name__ == '__main__':
	main()
