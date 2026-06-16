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
  #text(size: 28pt, weight: "bold")[模式识别实验报告]
	#v(1cm)
  #text(size: 20pt)[基于 PCA 的图像压缩]
  #v(3cm)
  #text(size: 14pt)[姓名：#author]
  #v(0.5cm)
  #text(size: 14pt)[学号：#id]
  #v(1cm)
]

#pagebreak()

= 实验目的
1. 熟悉并掌握主成分分析的基本原理
2. 学会应用主成分分析实现数据降维，并应用到图像压缩

= 实验要求
1. 提交实验报告，要求有适当步骤说明和结果分析
2. 将代码和结果打包提交
3. 不能直接调用现有的库函数提供的 PCA 接口

= 实验内容
1. 按照主成分分析的原理实现 PCA 函数接口
2. 利用实现的 PCA 函数对图像数据进行压缩和重建
3. 利用实现的 PCA 函数对高维数据进行低维可视化

= 实验内容

== 实现 PCA 函数接口
实现一个你自己的 PCA 函数。PCA 函数的主要流程是：先对计算数据的协方差矩阵，然后在对协方差矩阵进行 SVD 分解，得到对应的特征值和特征向量。

== PCA 的基本应用
1. 利用实现的 PCA 函数，对 Eigen Face 数据集中的灰度人脸数据进行压缩和重建。数据位于 `data/faces.mat`。利用 PCA 对这些人脸图像进行主成分分析，展示前 49 个的主成分，将结果保存为 `results/PCA/eigen_faces.jpg`。然后采用 PCA 对这些人脸数据降维到不同维度 $(10，50, 100, 150)$ 进行压缩，然后再重建，对比不同的压缩和重建效果，将结果保存为 `results/PCA/recovered_faces_top_xxx.jpg`。实验报告中要有压缩前，和不同压缩程度的结果结果对比。
2. 利用实现的 PCA 函数，对 `example.png` 彩色 RGB 图进行压缩和重建。数据位于 `data/woman.jpg`，对该图片分布降维到不同维度 $(10，50, 100, 150)$ 进行压缩，然后再重建，对比不同的压缩和重建效果。将结果保存为 `results/PCA/recovered_woman_top_xxx.jpg`。实验报告中要有压缩前，和不同压缩程度的结果结果对比。

= 实验原理

PCA 的思想是将高维数据投影到方差最大的方向上，从而在降维的同时尽可能保留数据的信息。

对输入数据 $X in RR^(n times d)$，其中 $n$ 为样本数量，$d$ 为特征维度，PCA 的主要步骤如下：

首先对数据归一化：

$ X_("centered") = X - bold(mu) $

其中 $bold(mu) = 1/n sum_(i=1)^n bold(x)_i$ 为各特征的均值向量。

接下来计算协方差矩阵：

$ C = (X_("centered")^T X_("centered")) / (n - 1) $

对协方差矩阵进行奇异值分解：

$ C = U S V^T $

其中 $U$ 的列向量为协方差矩阵的特征向量，也称为主成分方向；$S$ 的对角元素为对应的特征值，表示各主成分方向上的方差大小。

选取前 $k$ 个特征向量构成投影矩阵 $W = [bold(u)_1, bold(u)_2, ..., bold(u)_k] in RR^(d times k)$，将原始数据投影到低维空间：

$ X_("proj") = X_("centered") W $

重建数据时，将低维投影乘以投影矩阵的转置并加上均值：

$ X_("recon") = X_("proj") W^T + bold(mu) $

重建误差与舍弃的特征值之和成正比，即保留的特征值越多，重建质量越高。

= 实验过程

== PCA 实现

基于以上原理，可以很简单实现 pca 在 Python 中的实现：

```python
def pca(
    X: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # 数据中心化
    mean = np.mean(X, axis=0)
    X = X - mean

    # 计算协方差矩阵
    n = X.shape[0]
    cov = (X.T @ X) / (n - 1)

    # SVD 分解获取特征值和特征向量
    U, S, _ = np.linalg.svd(cov)

    # 取前 k 个特征值和特征向量
    eigen_values = S[:k].copy()
    eigen_vectors = U[:, :k].copy()

    # 投影到低维空间
    X_proj = X @ eigen_vectors

    # 重建数据
    X_recon = X_proj @ eigen_vectors.T + mean

    return X_proj, X_recon, eigen_values, eigen_vectors
```

== 特征脸可视化

该任务使用 `faces.mat` 数据集，其中包含 $5000$ 张 $32 times 32$ 的灰度人脸图像，每张图像被推平为 $1024$ 维向量储存。

计算完整的协方差矩阵并进行 SVD 分解，得到全部 $1024$ 个特征向量。将前 $49$ 个特征向量 reshape 为 $32 times 32$ 的图像并以 $7 times 7$ 网格展示。

```python
faces_data = scipy.io.loadmat(data_dir / 'faces.mat')
X = faces_data['X'].astype(np.float64)  # (5000, 1024)
n_samples, n_features = X.shape
size = int(np.sqrt(n_features))  # 32

X_centered = X - np.mean(X, axis=0)
cov_full = (X_centered.T @ X_centered) / (n_samples - 1)
U_full, _, _ = np.linalg.svd(cov_full)

fig, axes = plt.subplots(7, 7, figsize=(9, 9))
for i in range(49):
    r, c = divmod(i, 7)
    eigenface = U_full[:, i].reshape(size, size, order='F')
    axes[r, c].imshow(eigenface, cmap='gray')
    axes[r, c].axis('off')
```

== 人脸数据压缩重建

使用实现的 PCA 函数对人脸数据进行不同维度的压缩和重建。分别设置 $k = 10, 50, 100, 150$，比较不同压缩程度下的重建效果。

```python
ks = [10, 50, 100, 150]
sample_indices = [0, 10, 20, 30, 40]

for k in ks:
    _, X_recon, _, _ = pca(X, k)

    fig, axes = plt.subplots(2, len(sample_indices), figsize=(10, 4.5))
    for j, idx in enumerate(sample_indices):
        axes[0, j].imshow(X[idx].reshape(size, size, order='F'), cmap='gray')
        axes[0, j].axis('off')
        axes[1, j].imshow(X_recon[idx].reshape(size, size, order='F'), cmap='gray')
        axes[1, j].axis('off')
```

== 彩色图像压缩重建

彩色 RGB 图像做 PCA 的方案有不少，这里选了最简单的方案，即对每个通道独立调用 `pca()` 函数进行压缩和重建，最后将通道合并后导出。

```python
img = cv2_imread(data_dir / 'woman.png')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
h, w, channels = img.shape

for k in ks:
    img_recon = np.zeros_like(img)

    # 对每个颜色通道分别进行 PCA
    for ch in range(channels):
        channel = img[:, :, ch]  # (h, w)
        _, ch_recon, _, _ = pca(channel, k)
        img_recon[:, :, ch] = np.clip(ch_recon, 0, 255)

    img_recon = img_recon.astype(np.uint8)
    img_out = cv2.cvtColor(img_recon, cv2.COLOR_RGB2BGR)
```

= 实验结果

== 特征脸可视化

#figure(
  image("results/PCA/eigen_faces.jpg", width: 80%),
  caption: [前 49 个特征脸],
)

前 49 个特征脸展示了人脸数据集中最主要的变化模式。前几个特征脸对应方差最大的方向，捕捉了人脸整体亮度和大致轮廓的变化；后续特征脸逐渐关注更细节的特征，如眼睛、鼻子、嘴巴等局部区域的变化。

== 人脸数据压缩重建

#figure(
  image("results/PCA/recovered_faces_top_10.jpg", width: 80%),
  caption: [$k=10$ 时的人脸重建结果],
)

当 $k=10$ 时，仅保留 10 个主成分，重建结果较为模糊，人脸的整体轮廓可以辨识，但细节信息丢失严重。

#figure(
  image("results/PCA/recovered_faces_top_50.jpg", width: 80%),
  caption: [$k=50$ 时的人脸重建结果],
)

当 $k=50$ 时，重建质量明显提升，人脸的主要特征如眼睛、鼻子、嘴巴的形状更加清晰。

#figure(
  image("results/PCA/recovered_faces_top_100.jpg", width: 80%),
  caption: [$k=100$ 时的人脸重建结果],
)

当 $k=100$ 时，重建结果与原始图像已经非常接近，大部分细节特征得以保留。

#figure(
  image("results/PCA/recovered_faces_top_150.jpg", width: 80%),
  caption: [$k=150$ 时的人脸重建结果],
)

当 $k=150$ 时，重建结果几乎与原始图像无异，仅在极细微的纹理上存在差异。



== 彩色图像压缩重建

#figure(
  image("results/PCA/recovered_woman_top_10.jpg", width: 60%),
  caption: [$k=10$ 时的彩色图像重建结果],
)

当 $k=10$ 时，重建结果出现明显的模糊和色彩失真。

由于每个通道独立进行 PCA，低维度下各通道的重建误差会叠加，导致整体视觉效果较差。

#figure(
  image("results/PCA/recovered_woman_top_50.jpg", width: 60%),
  caption: [$k=50$ 时的彩色图像重建结果],
)

当 $k=50$ 时，图像的主要轮廓和色彩分布已经基本正确，但细节区域如头发纹理、面部特征仍显得模糊。

#figure(
  image("results/PCA/recovered_woman_top_100.jpg", width: 60%),
  caption: [$k=100$ 时的彩色图像重建结果],
)

当 $k=100$ 时，重建质量进一步提升，图像细节更加丰富，色彩还原更加准确。

#figure(
  image("results/PCA/recovered_woman_top_150.jpg", width: 60%),
  caption: [$k=150$ 时的彩色图像重建结果],
)

当 $k=150$ 时，重建结果与原始图像在视觉上几乎没有区别，细节和色彩都得到了很好的保留。

#figure(
  image("data/woman.png", width: 60%),
  caption: [原始彩色图像],
)

对比原始图像，可见随着 $k$ 的增加，重建图像的质量逐渐提升，最终在 $k=150$ 时几乎完全恢复了原始图像的细节和色彩。