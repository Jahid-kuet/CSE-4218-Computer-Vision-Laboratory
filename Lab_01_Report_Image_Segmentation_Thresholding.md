# CSE 4218: Computer Vision Laboratory — Lab Report 01

| Field | Details |
| :--- | :--- |
| **Course** | CSE 4218: Computer Vision Laboratory |
| **Department** | Department of Computer Science and Engineering, KUET |
| **Lab No.** | 01 (Submitted for Lab 02) |
| **Topic** | Image Segmentation (Thresholding) |
| **Instructors** | Kazi Saeed Alam (Assistant Professor, CSE, KUET)<br>Md. Mubtashim Abrar Nihal (Lecturer, CSE, KUET) |
| **Student Name** | `[Enter Your Name]` |
| **Roll No.** | `[Enter Your Roll]` |
| **Section / Group** | `[Enter Section / Group]` |
| **Submission Date** | `[Enter Date]` |

---

## 1. Objectives

- To understand the fundamentals of image segmentation and its role in dividing an image into meaningful regions for computer vision analysis.
- To study, formalize, and implement global thresholding algorithms—**Iterative Global Thresholding** and **Otsu's Thresholding**—and analyze their performance and computational complexity.
- To compare how Iterative Global and Otsu's Thresholding behave differently on the same unevenly illuminated medical image (Slide 10 fundus image).
- To design and implement **Adaptive Thresholding** (using Moving Average and Local Statistics, Slide 11 Homework) in Python to overcome uneven illumination and shadows, reproducing the Slide 13 visualization and presenting input/output results.

---

## 2. Introduction

**Image segmentation** is the process of partitioning a digital image $f(x, y)$ into multiple disjoint, non-overlapping, and meaningful regions (or segments) based on shared visual properties such as pixel intensity, color, texture, or edges. Formally, for an image domain $R$, segmentation divides $R$ into $k$ sub-regions $R_1, R_2, \dots, R_k$ such that their union covers the entire image ($\bigcup_{i=1}^{k} R_i = R$), no two regions overlap ($R_i \cap R_j = \emptyset$ for $i \neq j$), and every region satisfies a homogeneity predicate.

**Why do we need image segmentation?** Raw images contain millions of pixels, making direct scene interpretation difficult. Segmentation simplifies image representation by isolating objects of interest from the background, enabling critical applications such as:

- **Medical image analysis** (e.g., extracting retinal blood vessels, tumors, or organs in fundus/MRI scans),
- **Optical Character Recognition (OCR)** and shadowed document binarization,
- **Industrial inspection and counting** (e.g., detecting defects or counting coins, grains, and components),
- **Autonomous driving and object recognition** (separating pedestrians, vehicles, and road boundaries).

Among the simplest and most widely used region-based segmentation techniques is **thresholding**, which converts a grayscale image into a binary image by comparing each pixel's intensity against one or more threshold values. Based on the Lab 01 lecture slides, this report examines the following thresholding approaches:

1. **Iterative Global Thresholding** (Ridler–Calvard / ISODATA method),
2. **Otsu's Thresholding** (maximum between-class variance method), and
3. **Adaptive Thresholding** — covering both **Moving Average** (1D zigzag scanning) and **Local Statistics** (2D local mean and local mean with standard deviation).

---

## 3. Discussion

### 3.1 Iterative Global Thresholding

**Definition:** Iterative Global Thresholding applies a single global threshold $T$ to every pixel in the image. Instead of choosing $T$ manually, it automatically estimates $T$ by iteratively updating it as the midpoint of the mean intensities of the two segmented classes.

**Mathematical Formulation:**

$$g(x, y) = \begin{cases} 255, & \text{if } f(x, y) > T \\ 0, & \text{otherwise} \end{cases}$$

**Applications:** Images with uniform illumination, high-contrast objects against a clean background, and industrial inspection or counting tasks.

**Pseudocode (Slide 4):**

```text
Algorithm: Iterative Global Thresholding
Input : Grayscale image f(x, y) of size M x N, convergence tolerance epsilon
Output: Binary image g(x, y), final threshold T

1. Initialize T = (min(f) + max(f)) / 2
2. Repeat:
     a. Partition pixels into G1 = { f(x, y) : f(x, y) > T }
        and G2 = { f(x, y) : f(x, y) <= T }
     b. If G1 is empty or G2 is empty: break
     c. Compute class means: mu1 = mean(G1), mu2 = mean(G2)
     d. Update T_new = (mu1 + mu2) / 2
     e. If |T_new - T| < epsilon:
            T = T_new
            break
     f. T = T_new
3. For every pixel (x, y):
     g(x, y) = 255 if f(x, y) > T else 0
4. Return g, T
```

**Complexity Analysis:**

- **Time Complexity:** Direct pixel partitioning scans all $MN$ pixels in every iteration, giving **$O(k \cdot MN)$**, where $k$ is the number of iterations until convergence (typically small, e.g., 7–21 iterations). If computed over a pre-built $L$-bin grayscale histogram ($L = 256$), the complexity improves to **$O(MN + kL)$**.
- **Space Complexity:** **$O(MN)$** to store the image and binary output (or $O(MN)$ with $O(L)$ auxiliary histogram space).

---

### 3.2 Otsu's Thresholding

**Definition:** Otsu's Thresholding automatically selects an optimal global threshold $T^*$ by exhaustively evaluating every candidate intensity level $t$ and choosing the one that **maximizes the between-class variance** $\sigma_B^2(t)$ (equivalently minimizing within-class variance).

**Mathematical Formulation:**

$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2, \qquad T^* = \arg\max_{t \in \{0, \dots, L-1\}} \sigma_B^2(t)$$

where $\omega_0, \omega_1$ are the class probabilities (weights) and $\mu_0, \mu_1$ are the class mean intensities of the background ($i \le t$) and foreground ($i > t$) classes, respectively.

**Applications:** Well-separated bimodal intensity classes, coin and grain segmentation, and uniformly lit documents.

**Pseudocode (Slide 8):**

```text
Algorithm: Otsu's Thresholding
Input : Grayscale image f(x, y) of size M x N with L gray levels (L = 256)
Output: Binary image g(x, y), optimal threshold T*

1. Compute normalized histogram p_i = n_i / (M * N) for i = 0, 1, ..., L - 1
2. Initialize max_var = -1, T* = 0
3. For each candidate threshold t = 0 to L - 2:
     a. Compute w0 = sum(p_i for i <= t) and w1 = 1 - w0
     b. If w0 == 0 or w1 == 0: continue
     c. Compute weighted class means:
          mu0 = sum(i * p_i for i <= t) / w0
          mu1 = sum(i * p_i for i >  t) / w1
     d. Compute between-class variance:
          var = w0 * w1 * (mu0 - mu1)^2
     e. If var > max_var:
          max_var = var
          T* = t
4. For every pixel (x, y):
     g(x, y) = 255 if f(x, y) > T* else 0
5. Return g, T*
```

**Complexity Analysis:**

- **Time Complexity:** Building the histogram takes $O(MN)$. Evaluating $\sigma_B^2(t)$ naively over all $L$ levels (as in Slide 9) takes **$O(MN + L^2)$**, which reduces to **$O(MN + L)$** using cumulative prefix sums. Since $L = 256$ is fixed, the runtime scales linearly as **$O(MN)$**.
- **Space Complexity:** **$O(MN)$** for the input/output images and **$O(L)$** extra space for the histogram.

---

### 3.3 Comparison: Iterative Global Thresholding vs. Otsu's Thresholding

| Feature | Iterative Global Thresholding | Otsu's Thresholding |
| :--- | :--- | :--- |
| **Optimization Criterion** | Midpoint of unweighted class means: $T = (\mu_1 + \mu_2)/2$ | Maximizes weighted between-class variance: $\omega_0\omega_1(\mu_0 - \mu_1)^2$ |
| **Search Strategy** | Iterative heuristic converging within tolerance $\varepsilon$ | Exhaustive search over all $L$ intensity levels (globally optimal) |
| **Determinism & Hyperparameters** | Depends on initial $T$ and stopping tolerance $\varepsilon$ | Fully deterministic and parameter-free |
| **Sensitivity to Skew / Class Imbalance** | Higher — sparse bright/dark tails shift the unweighted class mean | Lower — probability weights $\omega_0, \omega_1$ penalize extreme imbalances |
| **Time Complexity** | $O(k \cdot MN)$ pixel-scan; $O(MN + kL)$ histogram-based | $O(MN + L^2)$ direct; $O(MN + L) \approx O(MN)$ with cumulative sums |
| **Best Use Case** | Nearly symmetric bimodal histograms with uniform lighting | General global thresholding with overlapping or skewed classes |

#### Why Do the Two Approaches Perform Differently on the Same Fundus Image? (Slide 10 Analysis)

![Iterative Global vs Otsu on the Fundus Image](images/global_vs_otsu_fundus.png)

*Figure 1: Reproduction of Slide 10 comparing Iterative Global Thresholding ($T = 27.26$) and Otsu's Thresholding ($T = 20$) on the retinal fundus image (`1411 × 1411`), together with the grayscale histogram.*

Although both methods output a single global threshold for the exact same input image, they produce noticeably different binary segmentations because **they optimize different statistical objectives** on a **skewed, unimodal, unevenly illuminated histogram**:

1. **Histogram Shape & Uneven Illumination:** In the retinal fundus image, exact-zero black border pixels occupy **23.43%** of the image, most retinal tissue is tightly compressed into low intensities (median intensity = 22), and the bright optic disc creates a long right tail stretching up to intensity **218** (only 1% of pixels exceed 79). Because illumination falls off sharply toward the right edge, foreground tissue and dark background intensities overlap heavily.
2. **Why Iterative Global Picks a Higher Threshold ($T = 27.26$):** Iterative Global ignores class sizes and simply averages the two class means. The sparse bright optic-disc tail pulls $\mu_1$ upward to **40.90**, while $\mu_2 = 13.62$, causing the algorithm to settle at the midpoint $T = (13.62 + 40.90)/2 = \mathbf{27.26}$ after 21 iterations. This elevated threshold misclassifies **24.38%** of all image pixels (those in the intensity band $(20, 27.26]$) as black background, erasing large regions of dimmer retinal tissue and vessels on the right half of the retina.
3. **Why Otsu Performs Better Here ($T = 20$):** Otsu weights the squared mean separation by the class probability product $\omega_0 \omega_1$. This term peaks when the two classes are more balanced ($\omega_0 = 0.470$, $\omega_1 = 0.530$ at $T^* = \mathbf{20}$, with $\mu_0 = 8.23$ and $\mu_1 = 33.13$) rather than letting a small bright tail pull the threshold upward. Consequently, Otsu preserves significantly more retinal structure and blood vessels than Iterative Global.
4. **Remaining Limitation:** Because both algorithms still apply **one single global threshold**, even Otsu cannot fully recover the severely shadowed far-right edge of the fundus image. This limitation directly motivates **Adaptive Thresholding**.

---

### 3.4 Adaptive Thresholding (Lab 01 Homework — Slides 11–15)

**Definition:** Adaptive (or local) thresholding computes a **spatially varying threshold** $T(x, y)$ for each pixel based on the intensity statistics of its local neighborhood rather than the entire image.

**Why We Need Adaptive Thresholding:** Real-world photographs, scanned books, and medical images rarely have uniform illumination. Shadows, lighting gradients, and camera vignetting cause dark text on a brightly lit page region to have a **higher** intensity than blank white paper in a shadowed region. As shown in Figure 4 below, global Otsu ($T = 161$) completely turns the shadowed left side of the document solid black. Adaptive thresholding solves this by adjusting the threshold locally to track illumination changes smoothly across the image.

#### (a) Adaptive Thresholding using Moving Average (Slides 12, 14–15)

**Mathematical Formulation:** Pixels are traversed in a continuous **zigzag (boustrophedon) pattern** (reversing every odd row so adjacent pixels remain spatially close across row boundaries) to form a 1D sequence $z(k)$. At step $k$, the local mean of the last $n$ pixels is multiplied by a scaling constant $b$:

$$m(k) = \frac{1}{n} \sum_{i=k-n+1}^{k} z(i), \qquad T(k) = b \times m(k), \qquad g(k) = \begin{cases} 255, & \text{if } z(k) > T(k) \\ 0, & \text{otherwise} \end{cases}$$

**Pseudocode (Slide 14):**

```text
Algorithm: Adaptive Thresholding using Moving Average (Zigzag Scan)
Input : Grayscale image f(x, y) of size M x N, window length n, scale factor b
Output: Binary image g(x, y)

1. Reverse every odd row of f and flatten into a 1D zigzag sequence z(k)
2. Initialize moving_sum = 0
3. For k = 0 to (M * N - 1):
     a. moving_sum = moving_sum + z(k)
     b. If k >= n:
          moving_sum = moving_sum - z(k - n)
     c. m(k) = moving_sum / min(k + 1, n)
        (equivalently, m(k) = m(k-1) + [z(k) - z(k-n)] / n once window is full)
     d. T(k) = b * m(k)
     e. binary(k) = 255 if z(k) > T(k) else 0
4. Reshape binary back to M x N and restore odd-row orientation
5. Return output binary image g
```

**Complexity Analysis:** Updating the sliding sum takes $O(1)$ per pixel, yielding **$O(MN)$** time complexity (completely independent of window size $n$) and **$O(MN)$** space complexity.

#### (b) Adaptive Thresholding using Local Statistics (Slide 11 Homework & Slide 15)

**Mathematical Formulation:** For a 2D neighborhood of size $s \times s$ centered at $(x, y)$, we compute local statistics directly in 2D:

- **2D Local Mean Offset (Slide 15 / Slide 13 & OpenCV `ADAPTIVE_THRESH_MEAN_C`):**
  $$T(x, y) = m(x, y) - C$$
- **2D Local Mean & Standard Deviation (Slide 11 — Gonzalez & Woods Ch. 10.3.7 / Sauvola form):**
  $$T_{\text{GW}}(x, y) = a\,\sigma(x, y) + b\,m(x, y), \qquad T_{\text{Sauvola}}(x, y) = m(x, y)\left[1 + k\left(\frac{\sigma(x, y)}{R} - 1\right)\right]$$
  where $m(x, y)$ is the local mean, $\sigma(x, y)$ is the local standard deviation, $C$ is a noise-suppression constant, $k > 0$ adjusts contrast sensitivity, and $R = 128$ is the dynamic range of $\sigma$ for 8-bit grayscale images.

**Pseudocode:**

```text
Algorithm: Adaptive Thresholding using 2D Local Statistics
Input : Grayscale image f(x, y) of size M x N, odd window size s, parameters (C or k, R)
Output: Binary image g(x, y), threshold map T(x, y)

1. For every pixel (x, y), compute over the s x s local window:
     - Local mean:          m(x, y) = E[f]       (via box filter / integral image)
     - Local second moment: q(x, y) = E[f^2]     (needed for std. deviation variant)
     - Local std. dev.:     std(x, y) = sqrt(max(q(x, y) - m(x, y)^2, 0))
2. Compute spatially varying threshold:
     - Local Mean variant : T(x, y) = m(x, y) - C
     - Mean + Std variant : T(x, y) = m(x, y) * (1 + k * (std(x, y) / R - 1))
3. For every pixel (x, y):
     g(x, y) = 255 if f(x, y) > T(x, y) else 0
4. Return g, T
```

**Complexity Analysis:** A naive nested-loop implementation takes **$O(MN \cdot s^2)$** time. Using an integral image (summed-area table) or separable box filter (`cv2.boxFilter`), both local mean and local variance are computed in **$O(MN)$** time regardless of window size $s$, with **$O(MN)$** space complexity.

#### (c) Experimental Input & Output Results (Reproducing Slide 13)

The algorithms were implemented cleanly from scratch in Python inside [`Lab_01_Adaptive_Thresholding.ipynb`](Lab_01_Adaptive_Thresholding.ipynb) (without requiring `scikit-image`).

![Adaptive Thresholding Input and Output](images/adaptive_input_output.png)

*Figure 2: Input document image with severe left-side shadow (`384 × 191`) and binary output produced by our from-scratch 2D Local Mean Adaptive Thresholding (`window = 15 × 15`, `C = 5`). Pixel-wise match against OpenCV's `cv2.ADAPTIVE_THRESH_MEAN_C` is **99.54%** (foreground/text ratio = **17.11%**).*

![Full Slide 13 Reproduction](images/adaptive_slide13_reproduction.png)

*Figure 3: Complete reproduction of the Slide 13 four-panel visualization: (top-left) Input Image, (top-right) Adaptive Thresholding binary output, (bottom-left) 2D Adaptive Threshold Map smoothly tracking illumination from ~70 in the shadowed left edge to ~235 on the bright right edge, and (bottom-right) Local Mean and Adaptive Threshold variation across the first 1,000 raster pixels.*

![Comparison of Global Otsu and Adaptive Thresholding Methods](images/adaptive_methods_comparison.png)

*Figure 4: Direct comparison on the same shadowed document image. Global Otsu (`T = 161`) fails catastrophically in the shadowed left region (39.83% black pixels). All three adaptive methods cleanly recover the text: 1D Zigzag Moving Average (`n = 15, b = 0.90`, 11.85% black), 2D Local Mean (`15 × 15, C = 5`, 17.11% black), and 2D Local Mean & Std (`15 × 15, k = 0.20`, 12.21% black), which produces the cleanest background by suppressing noise in low-variance empty paper regions.*

**Parameter Sensitivity Notes:**
- Larger window sizes ($s$ or $n$) smooth the threshold map more strongly but may lose sensitivity to sharp shadow edges.
- Increasing $C$ (or decreasing $b$) suppresses background speckles in blank regions but can thin faint text strokes if set too high.
- Including local standard deviation $\sigma(x, y)$ excels on textured or creased paper because empty paper has very low $\sigma(x, y)$ (as shown in the bottom-right heatmap of Figure 4).

---

### 3.5 Computational Complexity Summary

| Algorithm | Time Complexity (Naive) | Time Complexity (Optimized) | Space Complexity | Handles Uneven Illumination? |
| :--- | :--- | :--- | :--- | :--- |
| **Iterative Global Thresholding** | $O(k \cdot MN)$ | $O(MN + kL)$ (histogram) | $O(MN)$ | No |
| **Otsu's Thresholding** | $O(MN + L^2)$ | $O(MN + L) \approx O(MN)$ | $O(MN)$ | No (better than Iterative on skewed unimodal images) |
| **Adaptive: Moving Average (1D Zigzag)** | $O(MN)$ | $O(MN)$ (sliding sum) | $O(MN)$ | Yes |
| **Adaptive: Local Mean (2D)** | $O(MN \cdot s^2)$ | $O(MN)$ (box filter / integral image) | $O(MN)$ | Yes |
| **Adaptive: Local Mean & Std (2D)** | $O(MN \cdot s^2)$ | $O(MN)$ (box filter on $f$ and $f^2$) | $O(MN)$ | Yes (best noise suppression) |

*(Here $M \times N$ = image dimensions, $L = 256$ = number of gray levels, $k$ = iteration count, $s \times s$ = 2D window size.)*

---

## 4. Conclusion

In this week's laboratory session, we studied and implemented image segmentation using thresholding—analyzing **Iterative Global Thresholding**, **Otsu's Thresholding**, and **Adaptive Thresholding** (using both Moving Average and Local Statistics). We verified mathematically and experimentally on the Slide 10 fundus image why Otsu's variance-maximizing threshold ($T = 20$) outperforms Iterative Global ($T = 27.26$) under skewed, overlapping illumination, and we successfully implemented adaptive thresholding in Python to reproduce the Slide 13 results on a severely shadowed document image. In the next lab, we will move on to **edge-based segmentation**.

---

## 5. References

1. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. Pearson, 2018, ch. 10, "Image Segmentation."
2. T. W. Ridler and S. Calvard, "Picture thresholding using an iterative selection method," *IEEE Trans. Syst., Man, Cybern.*, vol. 8, no. 8, pp. 630–632, Aug. 1978, doi: 10.1109/TSMC.1978.4310039.
3. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, Jan. 1979, doi: 10.1109/TSMC.1979.4310076.
4. M. Sezgin and B. Sankur, "Survey over image thresholding techniques and quantitative performance evaluation," *J. Electron. Imaging*, vol. 13, no. 1, pp. 146–165, Jan. 2004, doi: 10.1117/1.1631315.
5. OpenCV, "Image thresholding," *OpenCV Documentation*. [Online]. Available: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
