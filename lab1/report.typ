#set page(
  paper: "a4",
  margin: 1cm,
  numbering: "1",
)

#set text(
  font: "Source Han Serif SC",
  size: 12pt,
  lang: "zh",
)

#set par(
//   first-line-indent: (amount: 2em, all: true),
  justify: true,
  leading: 1em,
)

#set heading(numbering: (..nums) => {
  let ns = nums.pos()

  if ns.len() == 1 {
    numbering("一、", ns.first())
  } else {
    numbering("1.1", ..ns)
  }
})

#show heading.where(level: 1): it => {
  set text(size: 14pt, weight: "bold")
  v(1em)
  it
  v(0.5em)
}

#show math.equation: set text(font: ("New Computer Modern Math", "New Computer Modern"))
#show raw: set text(font: (
  (name: "DejaVu Sans Mono", covers: "latin-in-cjk"),
  "Source Han Serif SC",
))

#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.1": *
#show: codly-init.with()
#codly(languages: codly-languages)


#show figure.caption: set text(size: 10pt)

#let author = sys.inputs.at("author", default: "数据删除")
#let id = sys.inputs.at("id", default: "数据删除")

// 封面
#align(center)[
  #v(3cm)
  #text(size: 24pt, weight: "bold")[模式识别]
  #v(1cm)
  #text(size: 20pt)[全景图拼接作业实验报告]
  #v(3cm)
  #text(size: 14pt)[姓名：#author]
  #v(0.5cm)
  #text(size: 14pt)[学号：#id]
  #v(1cm)
]

#pagebreak()

= 实验目的
1. 熟悉 Harris ⻆点检测器的原理和基本使⽤
2. 熟悉 RANSAC 抽样⼀致⽅法的使⽤场景
3. 熟悉 HOG 描述⼦的基本原理

= 实验要求
1. 提交实验报告，要求有适当步骤说明和结果分析，对比
2. 将代码和结果打包提交
3. 全景图拼接实验可以使⽤现有的特征描述子实现
4. 不限制使用的语言和库

= 实验内容
1. 使用 Harris 焦点检测器寻找关键点。
2. 构建描述算子来描述图中的每个关键点，比较两幅图像的两组描述子，并进行匹配。
3. 根据一组匹配关键点，使⽤ RANSAC 进行仿射变换矩阵的计算。
4. 将第二幅图变换过来并覆盖在第⼀幅图上，拼接形成⼀个全景图像。
5. 实现不同的描述子，并得到不同的拼接结果。

= 实验过程

== Harris 角点算法

=== 实验原理

图像梯度是 Harris 角点检测的基础。对于图像 $I(x,y)$，二维梯度向量定义为：

$ nabla I(x,y) = mat((partial I) / (partial x); (partial I) / (partial y)) = mat(I_x; I_y) $

梯度幅值与方向分别为：

$ abs(nabla I(x,y)) = sqrt(I_x^2 + I_y^2), quad theta = tan^(-1) (I_y / I_x) $

这里使用 $3 times 3$ Sobel 算子计算偏导数 $I_x$ 与 $I_y$：

$ I_x = 1 / 3 mat(1, 0, -1; 1, 0, -1; 1, 0, -1) * I, quad
   I_y = 1 / 3 mat(1, 1, 1; 0, 0, 0; -1, -1, -1) * I $

其中 $*$ 表示二维离散卷积。梯度 $I_x$、$I_y$ 分别刻画 $x$ 和 $y$ 方向的局部灰度变化。

接下来计算图像中每个像素周围窗口沿不同方向平移时的灰度变化量。设窗口平移量为 $(u,v)$，窗口加权函数为 $w(x,y)$，则窗口平移后的灰度变化定义如下：

$ E(u,v) = sum_(x,y) w(x,y) [I(x+u,y+v) - I(x,y)]^2 $

对 $I(x+u,y+v)$ 在 $(x,y)$ 处做一阶泰勒展开：

$ I(x+u,y+v) approx I(x,y) + u I_x(x,y) + v I_y(x,y) $

代入 $E(u,v)$ 并整理为矩阵形式：

$ E(u,v) approx mat(u, v) M mat(u; v) $

其中 $M$ 为二阶矩矩阵：

$ M = sum_(x,y) w(x,y) mat(I_x^2, I_x I_y; I_x I_y, I_y^2) $

采用高斯窗口 $G_sigma$ 进行加权求和：

$ M = G_sigma * mat(I_x^2, I_x I_y; I_x I_y, I_y^2) $

设 $M$ 的特征值为 $lambda_1$、$lambda_2$，则 $det(M) = lambda_1 lambda_2$，$op("tr")(M) = lambda_1 + lambda_2$。Harris 角点响应函数定义为：

$ R = det(M) - k dot [op("tr")(M)]^2 = lambda_1 lambda_2 - k (lambda_1 + lambda_2)^2 $

其中 $k$ 为经验常数。$R$ 的取值决定了像素的局部结构类型。当 $R$ 值很大时，$lambda_1$ 与 $lambda_2$ 均较大，对应角点。

检测到角点候选后，经非极大值抑制和阈值筛选以去除假阳性点。非极大值抑制仅保留响应值在局部邻域内为极大值的像素；阈值筛选进一步过滤绝对响应过低或过密集的弱响应点。

=== 关键代码

`harris()` 函数完整实现，默认参数 $k = 0.04$、$op("threshold") = 0.01$：

```python
def harris(img: np.ndarray, k=0.04, threshold=0.01):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0
    Ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    Ixx, Iyy, Ixy = Ix**2, Iy**2, Ix * Iy
    Sxx = cv2.GaussianBlur(Ixx, (5, 5), 0)
    Syy = cv2.GaussianBlur(Iyy, (5, 5), 0)
    Sxy = cv2.GaussianBlur(Ixy, (5, 5), 0)
    detM = Sxx * Syy - Sxy**2
    traceM = Sxx + Syy
    R = detM - k * traceM**2
    R_dilated = cv2.dilate(R, np.ones((3, 3), dtype=np.uint8))
    py, px = np.where((R == R_dilated) & (R > threshold * R.max()))
    return [(i, j) for i, j in zip(py, px)], R
```

主函数对三幅图像调用 `harris()` 并在原图上以绿色圆点标记角点：

```python
img1 = cv2_imread(image_dir / 'sudoku.png')
img2 = cv2_imread(image_dir / 'uttower1.jpg')
img3 = cv2_imread(image_dir / 'uttower2.jpg')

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
```

== 关键点描述与匹配

=== 实验原理

采用库函数提供的 SIFT 和 HOG 两种描述子对 Harris 关键点的局部邻域进行特征表征，并通过欧氏距离完成两幅图像间关键点的匹配。

==== SIFT 描述子

SIFT 描述子以关键点为中心，在关键点尺度对应的模糊图像上，将关键点邻域划分为 $4 times 4$ 个网格单元，每个 cell 内统计 8 个方向的梯度方向直方图，最终形成 $4 times 4 times 8 = 128$ 维的描述向量：

$ bold(f)_(op("SIFT")) in RR^128 $

为实现旋转不变性，SIFT 将邻域内各像素的梯度方向旋转 $-theta_(op("keypoint"))$，其中 $theta_(op("keypoint"))$ 为关键点主方向。SIFT 描述子由梯度构成，因此对亮度平移具有天然不变性；对对比度变化，可通过描述子归一化修正：

$ bold(hat(f)) = bold(f) / norm(bold(f))_2 $

此外，将过大的梯度分量截断至 $<= 0.2$ 后再重新归一化，可降低高光等不可靠三维光照效应的影响。

==== HOG 描述子

HOG 描述子的核心流程为：调整图像尺寸、计算梯度图像、在 $8 times 8$ cell 内统计梯度方向直方图、以 $16 times 16$ block 为单位进行局部对比度归一化、串联所有 block 的归一化直方图形成特征向量。本实验所使用的 HOG 参数为：检测窗口 $32 times 32$，block 大小 $16 times 16$，含 $2 times 2$ 个 cell，block 滑动步长 $8 times 8$，cell 大小 $8 times 8$，方向 bin 数 9，采用 $0 degree$ 至 $180 degree$ 无符号梯度。归一化公式为：

$ bold(hat(v)) = bold(v) / sqrt(norm(bold(v))_2^2 + epsilon^2) $

与 SIFT 相比，HOG 更偏向固定窗口内的局部形状统计，对精确关键点匹配的区分性通常弱于 SIFT，尤其在视角变化或尺度变化较大时更容易产生误匹配。

==== 特征匹配与比率测试

设两幅图像中提取的描述子分别为 $bold(f)_i$ 与 $bold(g)_j$，使用欧氏距离即 $L_2$ 范数度量相似度：

$ d(bold(f)_i, bold(g)_j) = norm(bold(f)_i - bold(g)_j)_2 = sqrt(sum_(k=1)^D (f_(i,k) - g_(j,k))^2) $

匹配时选择最近邻作为候选匹配：

$ j^* = arg min_j d(bold(f)_i, bold(g)_j) $

为进一步去除歧义匹配，采用 Lowe 比率测试：设最近邻距离为 $d_1$，次近邻距离为 $d_2$，若满足 $d_1 / d_2 < T$，其中 $T = 0.75$，则保留该匹配；否则视为模糊匹配丢弃。比率测试的原理是：正确匹配的最近邻距离应显著小于次近邻距离，若两者相近则表明该关键点缺乏足够的区分性。

=== 关键代码

SIFT 描述子提取与比率测试筛选，使用 `BFMatcher` 匹配器：

```python
sift = cv2.SIFT_create()
_, sift_desc1 = sift.compute(gray1, cv_kp1)
_, sift_desc2 = sift.compute(gray2, cv_kp2)

bf = cv2.BFMatcher(cv2.NORM_L2)
raw = bf.knnMatch(sift_desc1, sift_desc2, k=2)
sift_matches = [m for m, n in raw if m.distance < 0.75 * n.distance]
```

`extract_hog()` 函数以 `half = 16` 进行边界检查，提取 $32 times 32$ 灰度 patch 并调用 `hog.compute()`：

```python
def extract_hog(gray, keypoints, hog, half):
    desc_list = []
    kp_list = []
    for py, px in keypoints:
        if not (half <= py < gray.shape[0] - half and
                half <= px < gray.shape[1] - half):
            continue
        patch = gray[py - half : py + half, px - half : px + half]
        desc = np.array(hog.compute(patch)).flatten()
        desc_list.append(desc)
        kp_list.append(cv2.KeyPoint(float(px), float(py), 16))
    return kp_list, np.array(desc_list, dtype=np.float32)

hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
hog_kp1, hog_desc1 = extract_hog(gray1, kp1_px, hog, half=16)
hog_kp2, hog_desc2 = extract_hog(gray2, kp2_px, hog, half=16)
```

== 全景图拼接

=== 实验原理

==== 仿射变换

二维仿射变换具有 6 个自由度，包括旋转、缩放、错切和平移，在齐次坐标下统一表示为：

$ mat(x'; y'; 1) = mat(a, b, t_x; c, d, t_y; 0, 0, 1) mat(x; y; 1) $

对 $N$ 组匹配点 $(x_i, y_i) <-> (x_i', y_i')$，可构造线性方程组 $A bold(theta) = bold(b)$，其中未知向量 $bold(theta) = (a, b, t_x, c, d, t_y)^T$。每组匹配点提供两个方程：

$ mat(x_i, y_i, 1, 0, 0, 0; 0, 0, 0, x_i, y_i, 1) bold(theta) = mat(x_i'; y_i') $

因此最少需 3 组非共线匹配点即可估计仿射变换参数。当 $N >= 3$ 时，使用最小二乘估计：

$ bold(hat(theta)) = arg min_bold(theta) norm(A bold(theta) - bold(b))_2^2 = (A^T A)^(-1) A^T bold(b) $

==== RANSAC 估计

直接使用全部匹配点进行最小二乘估计对离群点极其敏感。RANSAC 通过随机采样——模型拟合——内点计数的迭代策略，自动筛除离群点，仅使用内点估计变换参数。具体流程为：

+ 从匹配点集中随机采样 $n = 3$ 对点，估计候选仿射矩阵 $T$；
+ 对所有匹配点计算重投影误差 $e_i = norm(bold(p)_i' - T bold(p)_i)_2$；
+ 若 $e_i < t$，其中 $t = 5.0$ 像素，则该匹配点为内点；
+ 若内点数足够多，使用全部内点重新最小二乘估计 $T$；
+ 重复迭代至达到预设迭代次数或置信概率，保留内点数最多的变换。

设内点比例为 $w$，采样点数 $n = 3$，则单次采样全部为内点的概率为 $w^3$。期望至少一次采样全部为内点的概率 $p$ 需满足：

$ 1 - (1 - w^3)^K >= p => K >= (log(1 - p)) / (log(1 - w^3)) $

这里设置期望置信概率 $p = 0.99$，最大迭代次数 $op("maxIters") = 2000$，重投影误差阈值 $t = 5$ 像素。

==== 图像融合

获得从图像 $I_2$ 到 $I_1$ 坐标系的仿射变换 $T$ 后，须将 $I_2$ 经 $T$ 变换到统一画布中，并与 $I_1$ 融合。画布尺寸由两幅图像四角在参考坐标系下的包围盒确定：

$ p_(op("canvas")) = T p_2 quad (text("反向采样使用") T^(-1)) $

对于多图拼接，以第一幅图像坐标系为参考系，将后续每一对相邻图像的仿射变换通过 $3 times 3$ 齐次矩阵右乘的方式累积复合，最终将全部图像逐一变换到统一参考系中并融合。

融合策略如下：

$ w_1(p) = d_1(p) / (d_1(p) + d_2(p)), quad w_2(p) = 1 - w_1(p) $

其中 $d_1(p)$、$d_2(p)$ 分别为像素 $p$ 到两幅图像前景边界的最短欧氏距离。

=== 关键代码

RANSAC 仿射估计，重投影误差阈值 $5.0$ 像素，置信度 $0.99$：

```python
def estimate_affine(src_kps, dst_kps, matches, ransac_thresh=5.0):
    src_pts = np.zeros((len(matches), 2), dtype=np.float32)
    dst_pts = np.zeros((len(matches), 2), dtype=np.float32)
    for i, m in enumerate(matches):
        px_s, py_s = src_kps[m.queryIdx].pt
        src_pts[i] = [px_s, py_s]
        px_d, py_d = dst_kps[m.trainIdx].pt
        dst_pts[i] = [px_d, py_d]

    M, inliers = cv2.estimateAffine2D(
        src_pts, dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=2000, confidence=0.99,
    )
    if M is None:
        return np.eye(2, 3, dtype=np.float32), 0, len(matches)
    return M, int(inliers.sum()), len(matches)
```

双图拼接：计算包围盒、修正变换矩阵、warpAffine 与距离变换融合：

```python
def stitch_pair(src, dst, M):
    h_src, w_src = src.shape[:2]
    h_dst, w_dst = dst.shape[:2]
    M_64 = M.astype(np.float64)

    corners_src = np.array([[0,0,1],[w_src,0,1],[w_src,h_src,1],[0,h_src,1]], dtype=np.float64)
    warped_corners = (M_64 @ corners_src.T).T
    corners_dst = np.array([[0,0],[w_dst,0],[w_dst,h_dst],[0,h_dst]], dtype=np.float64)
    all_corners = np.vstack([warped_corners, corners_dst])

    x_min, y_min = int(np.floor(all_corners[:,0].min())), int(np.floor(all_corners[:,1].min()))
    x_max, y_max = int(np.ceil(all_corners[:,0].max())), int(np.ceil(all_corners[:,1].max()))
    canvas_w, canvas_h = x_max - x_min, y_max - y_min

    M_canvas = M_64.copy()
    M_canvas[0, 2] -= x_min
    M_canvas[1, 2] -= y_min
    warped = cv2.warpAffine(src, M_canvas, (canvas_w, canvas_h))

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[-y_min:-y_min+h_dst, -x_min:-x_min+w_dst] = dst
    return blend(canvas, warped)
```

Uttower 双图拼接编排：SIFT 与 HOG 两条独立流水线：

```python
def run_uttower():
    img2 = cv2_imread(image_dir / 'uttower1.jpg')
    img3 = cv2_imread(image_dir / 'uttower2.jpg')

    kp2_px, _ = harris(img2)
    kp3_px, _ = harris(img3)
    cv_kp2 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp2_px]
    cv_kp3 = [cv2.KeyPoint(float(px), float(py), 16) for py, px in kp3_px]

    sift = cv2.SIFT_create()
    _, sift_desc2 = sift.compute(gray2, cv_kp2)
    _, sift_desc3 = sift.compute(gray3, cv_kp3)
    sift_raw = bf.knnMatch(sift_desc2, sift_desc3, k=2)
    sift_matches = [m for m, n in sift_raw if m.distance < 0.75 * n.distance]

    M_sift, sift_inliers, _ = estimate_affine(cv_kp2, cv_kp3, sift_matches)
    sift_result = stitch_pair(img2, img3, M_sift)
    cv2_imwrite(results_dir / 'uttower_stitching_sift.png', sift_result)
```

Yosemite 多图顺序拼接：逐对匹配、累积变换、统一画布融合：

```python
def run_yosemite():
    images = [cv2_imread(image_dir / f'yosemite{i}.jpg') for i in range(1, 5)]
    # Harris + SIFT 对所有图像
    ...
    # 相邻图像对匹配与 RANSAC
    for i in range(3):
        M, _, _ = estimate_affine(all_sift_kps[i], all_sift_kps[i+1], pair_matches[i])
        pair_Ms.append(M)

    # 累积变换：各图像映射到图像 0 的参考系
    cum_Ms = [np.eye(2, 3, dtype=np.float32)]
    cum_M = np.eye(2, 3, dtype=np.float32)
    for i in range(3):
        M_inv = cv2.invertAffineTransform(pair_Ms[i])
        cum_M = compose_affine_matrices([cum_M, M_inv])
        cum_Ms.append(cum_M)

    result = stitch_sequential(images, cum_Ms)
    cv2_imwrite(results_dir / 'yosemite_stitching.png', result)
```

= 实验结果

=== Harris 角点检测

#figure(
  image("results/1/sudoku_keypoints.png", width: 50%),
  caption: [sudoku.png 的 Harris 角点检测结果，$k=0.04$，$op("threshold")=0.01$],
)

角点主要集中在棋盘格交叉点和文字边界处。棋盘格交叉点在水平和垂直两个方向上灰度变化均剧烈，因此 Harris 响应值 $R$ 较大，被稳定检出；数字边缘和纸张边界处仅存在单一方向的灰度变化，但由于纹理较强，部分边缘像素也可能被赋予较高的 $R$ 值而作为假阳性保留。

#figure(
  image("results/1/uttower1_keypoints.jpg", width: 80%),
  caption: [uttower1.jpg 的 Harris 角点检测结果],
)

#figure(
  image("results/1/uttower2_keypoints.jpg", width: 80%),
  caption: [uttower2.jpg 的 Harris 角点检测结果],
)

Uttower 场景中，角点主要出现在建筑边缘、窗户角点、树木纹理以及地面结构处。两幅图像的重叠区域，即钟楼附近，检测到了大量共同角点，为后续特征匹配提供了充分的候选关键点。

=== 关键点匹配

#figure(
  image("results/1/uttower_match.png", width: 100%),
  caption: [uttower1 与 uttower2 的 SIFT，上半为绿色匹配线，与 HOG，下半为红色匹配线，特征匹配结果。比率测试阈值 $T=0.75$。],
)

经比率测试筛选后，SIFT 描述子得到的匹配对数量少于 HOG。从匹配可视化图中可以观察到，SIFT 匹配线较为稀疏但几何一致性较好，匹配线基本平行；HOG 匹配线数量更多但存在部分明显交叉的误匹配线。在 RANSAC 仿射估计中，HOG 的初始匹配基数远大于 SIFT，内点绝对数量也多于 SIFT，但 SIFT 匹配的几何精度更高。

=== 全景拼接

#figure(
  image("results/1/uttower_stitching_sift.png", width: 100%),
  caption: [基于 SIFT 描述子的 Uttower 拼接结果],
)

#figure(
  image("results/1/uttower_stitching_hog.png", width: 100%),
  caption: [基于 HOG 描述子的 Uttower 拼接结果],
)

从结果来看，二者的拼接效果没有明显差异。

#figure(
  image("results/1/yosemite_stitching.png", width: 100%),
  caption: [基于 SIFT 描述子的 Yosemite 四幅图像顺序拼接结果],
)

Yosemite 多图拼接中，相邻图像对的 RANSAC 内点率均处于较高水平，表明各相邻图像对间的特征匹配质量较高。拼接结果中远山轮廓和天空区域过渡较为自然，未见明显的接缝或错位。由于采用距离变换羽化融合策略，重叠区域的亮度过渡平滑，未出现硬边界痕迹。