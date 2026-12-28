# CSE 4218: Computer Vision Laboratory

Lab materials, Python implementations, visualizations, and reports for **CSE 4218: Computer Vision Laboratory**, Department of Computer Science and Engineering, Khulna University of Engineering & Technology (KUET).

**Course Teachers:**
- Kazi Saeed Alam, Assistant Professor, CSE, KUET
- Md. Mubtashim Abrar Nihal, Lecturer, CSE, KUET

---

## Lab Contents

### Lab 01 — Image Segmentation (Thresholding)

Covers **Iterative Global Thresholding**, **Otsu's Thresholding** (including Slide 10 fundus comparison), and **Adaptive Thresholding** (Slide 11 homework: 1D zigzag Moving Average & 2D Local Statistics, reproducing Slide 13).

| File | Description |
| :--- | :--- |
| [`Lab_01_Adaptive_Thresholding.ipynb`](Lab_01_Adaptive_Thresholding.ipynb) | Executed, beginner-friendly Jupyter notebook implementing all algorithms from scratch (`cv2`, `numpy`, `matplotlib`) |
| [`Lab_01_Report_Image_Segmentation_Thresholding.docx`](Lab_01_Report_Image_Segmentation_Thresholding.docx) | Formatted Word lab report (Objectives, Introduction, Discussion, Complexity Analysis, Conclusion, References) |
| [`Lab_01_Report_Image_Segmentation_Thresholding.md`](Lab_01_Report_Image_Segmentation_Thresholding.md) | Markdown version of the Lab 01 report |
| [`Lab 01 + Image Segmentation (Thresholding).pptx`](Lab%2001%20+%20Image%20Segmentation%20(Thresholding).pptx) | Lecture slides for Lab 01 |
| [`images/`](images/) | Extracted input images and generated high-DPI comparison figures |

#### Sample Output (Adaptive Thresholding — Slide 13 Reproduction)

![Adaptive Thresholding Slide 13 Reproduction](images/adaptive_slide13_reproduction.png)

---

## How to Run the Notebook

```bash
pip install opencv-python numpy matplotlib jupyter
jupyter notebook Lab_01_Adaptive_Thresholding.ipynb
```

> No `scikit-image` dependency is required; input images are included in `images/`.
