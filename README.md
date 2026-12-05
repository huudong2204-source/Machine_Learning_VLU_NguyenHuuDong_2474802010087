# MACHINE LEARNING VLU – TỔNG HỢP 9 BÀI LAB THỰC HÀNH

### Hệ thống bài thực hành Học máy có giám sát, không giám sát và đánh giá mô hình

<p align="center"><strong>MÔN HỌC: HỌC MÁY VÀ ỨNG DỤNG</strong></p>

<p align="center">Nguyễn Hữu Đồng (2474802010087) | Trường Đại học Văn Lang (VLU)</p>

---

## 1. Giới thiệu dự án

Kho lưu trữ **`Machine_Learning_VLU_NguyenHuuDong_2474802010087`** tập hợp **9 bài Lab thực hành** của môn **Học máy và ứng dụng**. Các bài Lab đi theo lộ trình từ cơ bản đến nâng cao: bắt đầu từ **Hồi quy tuyến tính**, qua các mô hình phân loại (**Logistic Regression, Naive Bayes, KNN, Decision Tree / Random Forest, SVM**), phần **đánh giá mô hình trên dữ liệu lệch lớp**, **phân cụm không giám sát (K-Means, DBSCAN)** và kết thúc ở **Mạng nơ-ron nhiều lớp (MLP)**.

Điểm chung của các bài Lab là **hai cách tiếp cận song song**:

1. **Tự cài đặt thủ công** bằng Python thuần / NumPy để hiểu bản chất thuật toán: nghiệm OLS, Gradient Descent, định lý Bayes, Laplace smoothing, khoảng cách Euclid, Gini Gain, khoảng cách tới siêu phẳng SVM, ma trận nhầm lẫn, đường ROC, vòng lặp K-Means, hệ số Silhouette, lan truyền tiến của MLP.
2. **Đối chiếu bằng `scikit-learn`** để kiểm chứng kết quả tự cài đặt, sau đó mở rộng sang dò siêu tham số (`cross_val_score`, `GridSearchCV`), chọn ngưỡng quyết định và so sánh nhiều mô hình trên cùng một tập dữ liệu.

> **Lưu ý:** Dữ liệu trong kho là các tệp CSV **nhỏ, mang tính học thuật / tổng hợp** (từ **60** đến **1.200** dòng), kết hợp với một số bộ dữ liệu có sẵn của `scikit-learn` (`load_digits`, `make_blobs`, `make_classification`, ảnh mẫu `china.jpg` / `flower.jpg`). Vì vậy, các con số trong README này dùng để **minh họa nguyên lý thuật toán**, không đại diện cho hiệu năng trên dữ liệu thực tế quy mô lớn. Ngoài ra, **Lab 2** và **Lab 5** được viết dưới dạng script `.py` (không lưu output), còn notebook **Lab 4** chưa lưu kết quả thực thi.

---

## 2. Mục tiêu dự án

- Nắm vững quy trình xây dựng mô hình học máy: đọc dữ liệu, tiền xử lý, chia tập train/test, huấn luyện, đánh giá và trực quan hóa.
- Hiểu bản chất toán học của **hồi quy tuyến tính** (hàm mất mát MSE, nghiệm giải tích OLS, Gradient Descent, ảnh hưởng của tốc độ học và chuẩn hóa).
- Thực hành các mô hình **phân loại có giám sát**: Logistic Regression, Naive Bayes (Multinomial / Gaussian), KNN, Decision Tree, Random Forest, SVM và MLP.
- Đánh giá đúng mô hình phân loại bằng **Confusion Matrix, Precision, Recall, F1, ROC–AUC**, đặc biệt trên **dữ liệu lệch lớp** (chọn ngưỡng, chia phân tầng, `class_weight`).
- Hiểu vai trò của **chuẩn hóa dữ liệu** (`StandardScaler`) với các mô hình dựa trên khoảng cách hoặc gradient (KNN, SVM, K-Means, MLP).
- Biết **chọn siêu tham số** bằng kiểm định chéo (`k` của KNN, `max_depth` / `min_samples_leaf` của cây, `C` / `gamma` của SVM, `alpha` / cấu trúc mạng của MLP).
- Thực hành **học không giám sát**: K-Means (Elbow, Silhouette, `k-means++`), lượng tử hóa màu ảnh và DBSCAN.
- Nhận diện các **giới hạn thực tế** của mô hình: quá khớp, khả năng ngoại suy, độ nhạy với ngoại lai và chi phí thời gian huấn luyện.

---

## 3. Nội dung 9 bài Lab

| Bài Lab | Thư mục | Chủ đề chính | Nội dung thực hành nổi bật | Dữ liệu sử dụng |
|:---:|---|---|---|---|
| **Lab 1** | `LAB1` | Hồi quy tuyến tính | Tính MSE thủ công, nghiệm OLS giải tích, `LinearRegression`, Gradient Descent kèm chuẩn hóa Z-score, khảo sát tốc độ học, hồi quy đa biến, cảnh báo ngoại suy | `gia_nha.csv` (60 dòng, đọc từ Google Drive) |
| **Lab 2** | `lab02` | Hồi quy Logistic & chỉ số phân loại | 6 script: hàm Sigmoid, `LogisticRegression` một biến, tự tính Accuracy / Precision / Recall / F1 từ ma trận nhầm lẫn, dò ngưỡng tối ưu F1, so sánh `pos_label` | `data/sinh_vien.csv` (120 dòng) |
| **Lab 3** | `Lab3_Naive_Bayes` | Naive Bayes | Định lý Bayes tính tay (xét nghiệm y tế, phế phẩm), Bag-of-Words, lọc tin rác bằng `MultinomialNB`, tự cài đặt Laplace smoothing, `GaussianNB` so với Logistic | `tin_nhan.csv` (300), `sinh_vien.csv` (120) |
| **Lab 4** | `LAB4` | K-Láng giềng gần nhất (KNN) | Khoảng cách Euclid & Z-score thủ công, KNN biểu quyết tay, ảnh hưởng của `StandardScaler`, chọn `k` bằng 5-fold CV, so sánh với Logistic / GaussianNB, `KNeighborsRegressor` & ngoại suy | `sinh_vien_mo_rong.csv` (120), `hai_vang_trang.csv` (300), `gia_nha.csv` (60) |
| **Lab 5** | `LAB5` | Cây quyết định & Rừng ngẫu nhiên | Cây 5 lá / cây sâu 2, tự tính Gini Gain, Gini vs Entropy theo `max_depth`, cắt tỉa bằng `min_samples_leaf`, MDI vs Permutation Importance, hồi quy & ngoại suy | `data/khach_vay.csv` (600), `data/gia_nha.csv` (60) |
| **Lab 6** | `Lab6_SVM` | Máy vectơ hỗ trợ (SVM) | Lề & vectơ hỗ trợ, tham số `C` & chuẩn hóa, ánh xạ `(x, x²)`, kernel `linear` / `poly` / `rbf`, `GridSearchCV` cho `C`–`gamma`, ảnh chữ số, đo thời gian `SVC` vs `LinearSVC` | 3 tệp CSV + `make_blobs`, `load_digits`, `make_classification` |
| **Lab 7** | `Lab7_Danh_Gia_Mo_Hinh` | Đánh giá mô hình | Accuracy trên dữ liệu lệch lớp, ma trận nhầm lẫn, Precision / Recall / F1, chọn ngưỡng trên xác suất out-of-fold, ROC–AUC của 5 mô hình, chia phân tầng, `class_weight`, độ nhạy MAE / RMSE / R² | `sinh_vien_bo_hoc.csv` (1.200), `gia_nha.csv` (60), `load_digits` |
| **Lab 8** | `Lab8_KMeans` | Phân cụm K-Means & DBSCAN | K-Means từng vòng, phân khúc khách hàng, Elbow & Silhouette, `k-means++` vs `random`, lượng tử hóa màu ảnh, DBSCAN trên hai vầng trăng, phân cụm ảnh chữ số | `khach_hang.csv` (210), `hai_vang_trang.csv` (300), `china.jpg`, `flower.jpg`, `load_digits` |
| **Lab 9** | `Lab9_MLP` | Mạng nơ-ron nhiều lớp (MLP) | Lan truyền tiến thủ công, học XOR, số nơ-ron ẩn & `alpha`, chuẩn hóa, dừng sớm, hàm kích hoạt, tốc độ học, `GridSearchCV`, `MLPRegressor` & ngoại suy | `xor.csv` (400), `hai_vang_trang.csv`, `sinh_vien_mo_rong.csv`, `gia_nha.csv`, `load_digits` |

---

## 4. Công nghệ và thư viện sử dụng

| Công nghệ / Thư viện | Vai trò |
|---|---|
| **Python 3** | Ngôn ngữ lập trình chính cho toàn bộ 9 bài Lab. |
| **Jupyter Notebook / Google Colab** | Môi trường chạy các notebook `.ipynb` (Lab 1, 3, 4, 6, 7, 8, 9); Lab 1 được thiết kế cho Google Colab (`google.colab.drive`). |
| **NumPy** | Tính toán ma trận/vectơ, tự cài đặt OLS, Gradient Descent, Z-score, khoảng cách Euclid, Gini, ma trận nhầm lẫn, ROC, K-Means, lan truyền tiến; `numpy.linalg.lstsq`. |
| **Pandas** | Đọc và khám phá dữ liệu CSV, thống kê mô tả, `crosstab`, bảng kết quả so sánh mô hình. |
| **Matplotlib** | Vẽ scatter plot, đường hồi quy, đường cong MSE / loss, sơ đồ lề SVM, ROC, Elbow / Silhouette, ảnh giảm màu; lưu các tệp `.png`. |
| **Scikit-learn** | Mô hình (`LinearRegression`, `LogisticRegression`, `MultinomialNB`, `GaussianNB`, `KNeighbors*`, `DecisionTree*`, `RandomForest*`, `SVC`, `LinearSVC`, `KMeans`, `DBSCAN`, `MLP*`, `DummyClassifier`), tiền xử lý (`StandardScaler`, `CountVectorizer`, `make_pipeline`), chọn mô hình (`train_test_split`, `cross_val_score`, `cross_val_predict`, `cross_validate`, `GridSearchCV`), độ đo và bộ dữ liệu mẫu. |
| **SciPy** | `scipy.spatial.distance.cdist` (K-Means & Silhouette thủ công – Lab 8), `scipy.special.expit` (hàm sigmoid – Lab 9). |
| **Pillow (PIL)** | Mở/hiển thị ảnh trong Lab 2 (`bai3.py`), xử lý ảnh trong Lab 8; đồng thời là phụ thuộc của `sklearn.datasets.load_sample_image`. |
| **Thư viện chuẩn Python** | `collections.Counter` (Naive Bayes thủ công – Lab 3), `pathlib.Path` (Lab 8), `time.perf_counter` (đo thời gian – Lab 6), `os` (Lab 2). |

---

## 5. Thuật toán và phương pháp

### 5.1. Hồi quy tuyến tính (Linear Regression – Lab 1)

Mô hình dự đoán giá trị liên tục bằng một đường thẳng (hoặc siêu phẳng khi có nhiều biến):

`ŷ = w × x + b`

`MSE = (1 / n) × Σ (y_i - ŷ_i)²`

**Nghiệm giải tích OLS** (tự cài đặt bằng NumPy và đối chiếu với `LinearRegression`):

`w = Σ (x_i - x̄)(y_i - ȳ) / Σ (x_i - x̄)²`

`b = ȳ - w × x̄`

**Gradient Descent** với tốc độ học `η`:

`w = w - η × (2 / n) × Σ (ŷ_i - y_i) × x_i`

`b = b - η × (2 / n) × Σ (ŷ_i - y_i)`

**Chuẩn hóa Z-score và quy đổi tham số ngược về thang gốc** (huấn luyện trên `x'` với tham số `w'`, `b'`):

`x' = (x - x̄) / σ_x`

`w = w' / σ_x`

`b = b' - (w' × x̄) / σ_x`

**Các chỉ số đánh giá hồi quy:**

`MAE = (1 / n) × Σ |y_i - ŷ_i|`

`RMSE = √MSE`

`R² = 1 - Σ (y_i - ŷ_i)² / Σ (y_i - ȳ)²`

Trong đó:

- `x`: Diện tích (m²).
- `y`, `ŷ`: Giá nhà thực tế và giá nhà dự đoán (tỷ đồng).
- `x̄`, `ȳ`: Giá trị trung bình của `x` và `y`.
- `σ_x`: Độ lệch chuẩn của `x`; `n`: Số mẫu dữ liệu.

**Vai trò:** Mô hình nền tảng giúp hiểu hàm mất mát, tối ưu hóa và cách đánh giá mô hình hồi quy; là mốc so sánh cho KNN, cây, rừng và MLP ở các Lab sau.

### 5.2. Hồi quy Logistic và Hàm Sigmoid (Logistic Regression – Lab 2)

Logistic Regression ánh xạ tổ hợp tuyến tính về xác suất trong khoảng `(0, 1)` bằng hàm Sigmoid, sau đó phân loại theo ngưỡng `t`:

`z = wᵀx + b`

`p = σ(z) = 1 / (1 + e^(-z))`

`ŷ = 1 nếu p ≥ t, ngược lại 0`

Các độ đo phân loại được tính thủ công từ ma trận nhầm lẫn (`TP`, `TN`, `FP`, `FN`):

`Accuracy = (TP + TN) / (TP + TN + FP + FN)`

`Precision = TP / (TP + FP)`

`Recall = TP / (TP + FN)`

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

Trong đó: `p` là xác suất sinh viên qua môn, `t` là ngưỡng quyết định (mặc định `0.5`, được khảo sát từ `0.05` đến `0.95`). Tham số `pos_label` quyết định lớp nào được coi là "dương tính"; đổi `pos_label=1` sang `pos_label=0` làm hoán đổi vai trò các ô trong ma trận nhầm lẫn nên Precision / Recall thay đổi.

**Vai trò:** Mô hình phân loại nhị phân cơ bản, cho đầu ra xác suất để có thể điều chỉnh ngưỡng theo mục tiêu (ưu tiên Precision hay Recall).

### 5.3. Phân loại Naive Bayes (Lab 3)

Dựa trên định lý Bayes với giả định các đặc trưng độc lập có điều kiện theo lớp:

`P(A | B) = [ P(B | A) × P(A) ] / P(B)`

`ŷ = argmax_c [ P(c) × Π P(x_j | c) ]`

**Multinomial Naive Bayes** cho văn bản biểu diễn bằng **Bag-of-Words** (`CountVectorizer`), với **Laplace smoothing** để tránh hiện tượng *Zero Frequency* (một từ chưa từng xuất hiện trong lớp làm cả tích xác suất bằng 0):

`P(w | c) = (N_(w,c) + α) / (N_c + α × |V|)`

**Gaussian Naive Bayes** cho dữ liệu liên tục (giờ ôn, điểm giữa kỳ):

`P(x_j | c) = [ 1 / √(2π × σ²_(c,j)) ] × exp( -(x_j - μ_(c,j))² / (2 × σ²_(c,j)) )`

Trong đó: `N_(w,c)` là số lần từ `w` xuất hiện trong lớp `c`, `N_c` là tổng số từ của lớp `c`, `|V|` là kích thước từ điển, `α` là hệ số làm trơn (`alpha=1.0`), `μ_(c,j)` và `σ_(c,j)` là trung bình và độ lệch chuẩn của đặc trưng `j` trong lớp `c` (`theta_`, `var_`).

**Vai trò:** Mô hình xác suất đơn giản, huấn luyện rất nhanh, phù hợp cho bài toán lọc tin rác và làm baseline cho dữ liệu liên tục.

### 5.4. K-Láng giềng gần nhất (KNN – Lab 4)

KNN dự đoán dựa trên `k` điểm huấn luyện gần nhất theo khoảng cách Euclid; vì phụ thuộc trực tiếp vào thang đo nên cần chuẩn hóa Z-score (`StandardScaler`):

`d(u, v) = √[ Σ (u_j - v_j)² ]`

`z_j = (x_j - μ_j) / σ_j`

`ŷ_cls = lớp chiếm đa số trong tập N_k(x)`

`ŷ_reg = (1 / k) × Σ y_i   (với i ∈ N_k(x))`

Trong đó: `N_k(x)` là tập `k` láng giềng gần nhất của `x`; `k` được chọn trong các giá trị lẻ `1, 3, ..., 51` bằng **5-fold Cross-Validation** (`cross_val_score`). Bản hồi quy dùng `KNeighborsRegressor(n_neighbors=5)`.

**Vai trò:** Mô hình phi tham số, trực quan, minh họa rõ tác động của chuẩn hóa, của đặc trưng nhiễu (`chi_tieu`) và của siêu tham số `k` lên độ chệch – phương sai; đồng thời cho thấy KNN không ngoại suy được ngoài miền dữ liệu.

### 5.5. Cây quyết định và Rừng ngẫu nhiên (Decision Tree & Random Forest – Lab 5)

Cây quyết định chia dữ liệu bằng các câu hỏi dạng `x_j ≤ t` sao cho độ "vẩn đục" giảm nhiều nhất:

`G(S) = 1 - Σ p_c²`  *(Gini Impurity)*

`H(S) = -Σ p_c × log₂(p_c)`  *(Entropy)*

`G_split = (|S_L| / |S|) × G(S_L) + (|S_R| / |S|) × G(S_R)`

`Gain = G(S) - G_split`

Ngưỡng `t` được thử tại trung điểm của hai giá trị liên tiếp của từng cột (tự cài đặt trong `src/tree_utils.py` và đối chiếu với `DecisionTreeClassifier(max_depth=1)`). **Random Forest** lấy trung bình (hồi quy) hoặc biểu quyết (phân loại) của `T = 200` cây:

`ŷ_RF(x) = (1 / T) × Σ ŷ_t(x)`

Trong đó: `p_c` là tỷ lệ mẫu lớp `c` trong nút `S`; `S_L`, `S_R` là hai nút con. Cây được **cắt tỉa** bằng `max_depth` (1–15), `max_leaf_nodes=5`, `min_samples_leaf` (1, 2, 5, 10, 20, 40). Độ quan trọng đặc trưng được so sánh giữa **MDI** (`feature_importances_`) và **Permutation Importance** (`n_repeats=20`), có thêm một cột nhiễu ngẫu nhiên `so_ngau_nhien` để kiểm tra độ tin cậy.

**Vai trò:** Mô hình dễ diễn giải, xử lý được quan hệ phi tuyến; Random Forest giảm phương sai so với một cây đơn lẻ.

### 5.6. Máy vectơ hỗ trợ (SVM – Lab 6)

SVM tìm siêu phẳng phân tách có **lề lớn nhất**; chỉ các **vectơ hỗ trợ** (điểm có `|f(x)| ≈ 1`) quyết định đường phân cách:

`f(x) = wᵀx + b`

`Độ rộng lề = 2 / ||w||`

`d(x) = |f(x)| / ||w||`

Bài toán lề mềm với siêu tham số `C` (nhãn `y_i ∈ {-1, +1}`):

`min  (1 / 2) × ||w||² + C × Σ ξ_i   với   y_i × (wᵀx_i + b) ≥ 1 - ξ_i,  ξ_i ≥ 0`

Biên cong đạt được bằng ánh xạ tường minh `φ(x) = (x, x²)` hoặc qua **kernel**: `linear`, `poly` (`degree` = 2, 3, 4) và `rbf`:

`K_RBF(x, x') = exp( -γ × ||x - x'||² )`

Trong đó: `C` lớn → lề hẹp, ít chấp nhận vi phạm; `γ` lớn → biên quyết định uốn lượn mạnh, dễ quá khớp. `SVC` (giải bài toán đối ngẫu có kernel) được so sánh về thời gian huấn luyện với `LinearSVC(dual=False)` (bộ giải tuyến tính chuyên biệt).

**Vai trò:** Mô hình phân loại mạnh trên dữ liệu kích thước vừa, đặc biệt hiệu quả với kernel RBF trên dữ liệu phi tuyến (hai vầng trăng, ảnh chữ số).

### 5.7. Đánh giá mô hình và Dữ liệu lệch lớp (Lab 7)

Trên dữ liệu lệch lớp (10% sinh viên bỏ học), Accuracy dễ gây hiểu lầm nên cần đọc **ma trận nhầm lẫn**, Precision / Recall / F1 và **đường ROC**:

`TPR = TP / (TP + FN)`

`FPR = FP / (FP + TN)`

`AUC = diện tích dưới đường cong ROC (TPR theo FPR)`

Ngưỡng quyết định được chọn trên **xác suất out-of-fold** (`p_oof`) của tập train (`cross_val_predict(cv=5, method='predict_proba')`) để không "nhìn trộm" tập test:

`t*_F1 = argmax_t F1(y, p_oof ≥ t)`

`t*_Recall = max { t : Recall(t) ≥ 0.8 }`

Các kỹ thuật bổ trợ: **chia phân tầng** (`stratify`) để giữ đúng tỷ lệ lớp ở tập test, **kiểm định chéo** (`cross_validate`) để đo độ dao động (`mean`, `std`), **trọng số lớp** `class_weight='balanced'` để tăng chi phí bỏ sót lớp thiểu số, và thí nghiệm cộng thêm 5 tỷ vào một dự đoán để so sánh **độ nhạy với ngoại lai** của MAE (tuyến tính theo sai số) với RMSE và `R²` (bình phương sai số).

**Vai trò:** Cung cấp bộ công cụ đánh giá đúng đắn, giúp chọn mô hình và ngưỡng phù hợp với mục tiêu nghiệp vụ (ví dụ: ưu tiên phát hiện sinh viên có nguy cơ bỏ học).

### 5.8. Phân cụm K-Means và DBSCAN (Lab 8)

K-Means lặp luân phiên hai bước **gán cụm – cập nhật tâm** cho tới khi nhãn không đổi, nhằm cực tiểu **Inertia** `J`:

`c_i = argmin_j ||x_i - μ_j||₂`

`μ_j = (1 / |C_j|) × Σ x_i   (với x_i ∈ C_j)`

`J = Σ ||x_i - μ_(c_i)||₂²`

Số cụm `K` được chọn bằng **Elbow** (điểm khuỷu tay của `J`) và **Silhouette**:

`a(i) = trung bình khoảng cách từ x_i tới các điểm khác cùng cụm C(i)`

`b(i) = min_{J' ≠ C(i)} [ trung bình khoảng cách từ x_i tới các điểm thuộc cụm J' ]`

`s(i) = (b(i) - a(i)) / max(a(i), b(i))`

Trong đó: `a(i)` là khoảng cách trung bình tới các điểm cùng cụm, `b(i)` là khoảng cách trung bình nhỏ nhất tới một cụm khác. Lab còn so sánh khởi tạo **`k-means++`** với **`random`**, dùng K-Means để **lượng tử hóa màu ảnh** (mỗi pixel lưu chỉ mục màu với `⌈log₂(K)⌉` bit), và chạy **DBSCAN** (`eps`, `min_samples=5`) trên dữ liệu phi cầu; chất lượng so với nhãn thật được đo bằng **Adjusted Rand Index (ARI)**.

**Vai trò:** Khám phá cấu trúc dữ liệu không nhãn (phân khúc khách hàng, nén màu ảnh) và hiểu giới hạn của K-Means với cụm không có dạng cầu.

### 5.9. Mạng nơ-ron nhiều lớp (MLP – Lab 9)

MLP xếp chồng các lớp tuyến tính và hàm kích hoạt phi tuyến; lan truyền tiến với một lớp ẩn:

`h = φ(W^(1) × x + b^(1))`

`p_hat = σ(W^(2) × h + b^(2))`

với `φ ∈ { ReLU(z) = max(0, z), tanh(z), σ(z), identity(z) = z }`. Bài toán **XOR** (không tách được tuyến tính) được giải bằng mạng 2 nơ-ron ẩn ReLU thiết kế tay:

`h_1 = x_1 + x_2`

`h_2 = max(0, x_1 + x_2 - 1)`

`ŷ = h_1 - 2 × h_2`

Hàm mất mát có **điều chuẩn L2** với hệ số `alpha`:

`L = L_CE + (alpha / (2n)) × Σ ||W^(l)||_F²`

Trong đó: `L_CE` là cross-entropy (phân loại) hoặc bình phương sai số (`MLPRegressor`), `n` là số mẫu. Các siêu tham số được khảo sát gồm số nơ-ron ẩn (`hidden_layer_sizes`), `alpha`, tốc độ học `learning_rate_init` (bộ tối ưu `adam`), bộ giải `lbfgs`, dừng sớm `early_stopping=True` và hàm kích hoạt.

**Vai trò:** Mô hình phi tuyến linh hoạt nhất trong 9 Lab, là cầu nối sang học sâu; đồng thời minh họa rõ rủi ro quá khớp và ngoại suy.

---

## 6. Quy trình thực nghiệm

```text
[1] Đọc dữ liệu
     │   pandas.read_csv(...)  /  sklearn.datasets (load_digits, make_blobs,
     │   make_classification, load_sample_image)
     ▼
[2] Tiền xử lý & Chuẩn hóa
     │   Kiểm tra giá trị thiếu, thống kê mô tả, chọn đặc trưng,
     │   Bag-of-Words (CountVectorizer), Z-score / StandardScaler
     ▼
[3] Chia tập Train / Test
     │   train_test_split (test_size = 0.2 / 0.25, random_state = 17 / 42),
     │   stratify = y cho bài toán phân loại
     ▼
[4] Tự cài đặt & Huấn luyện
     │   NumPy / Python thuần (OLS, Gradient Descent, Bayes, Euclid, Gini,
     │   K-Means, Silhouette, lan truyền tiến)  ──►  đối chiếu scikit-learn
     ▼
[5] Dò tham số & Ngưỡng
     │   cross_val_score / GridSearchCV (k, max_depth, C, gamma, alpha, ...),
     │   cross_val_predict (out-of-fold) để chọn ngưỡng theo F1 / Recall
     ▼
[6] Đánh giá & So sánh
     │   Phân loại: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
     │   Hồi quy  : MAE, MSE, RMSE, R²     |   Phân cụm: Inertia, Silhouette, ARI
     ▼
[7] Trực quan hóa & Lưu kết quả
         Matplotlib (scatter, đường hồi quy, loss, ROC, Elbow, ảnh giảm màu),
         lưu các tệp .png trong từng thư mục Lab
```

---

## 7. Cấu trúc thư mục

```text
Machine_Learning_VLU_NguyenHuuDong_2474802010087/
├── .gitignore
├── README.md
│
├── LAB1/                                   # Lab 1 – Hồi quy tuyến tính
│   └── lab1_Linear_Regression.ipynb
│
├── lab02/                                  # Lab 2 – Hồi quy Logistic
│   ├── code/
│   │   ├── bai1.py
│   │   ├── bai2.py
│   │   ├── bai3.py
│   │   ├── bai4.py
│   │   ├── bai5.py
│   │   └── bai6.py
│   ├── data/
│   │   └── sinh_vien.csv
│   └── output/
│       └── sigmoid.png
│
├── Lab3_Naive_Bayes/                       # Lab 3 – Naive Bayes
│   ├── Lab03_Naive_Bayes.ipynb
│   ├── sinh_vien.csv
│   └── tin_nhan.csv
│
├── LAB4/                                   # Lab 4 – KNN
│   ├── Lab_4.ipynb
│   ├── gia_nha.csv
│   ├── hai_vang_trang.csv
│   └── sinh_vien_mo_rong.csv
│
├── LAB5/                                   # Lab 5 – Decision Tree & Random Forest
│   ├── Bai1.py
│   ├── Bai2.py
│   ├── Bai3.py
│   ├── Bai4.py
│   ├── Bai5.py
│   ├── Bai6.py
│   ├── main.py
│   ├── README.md
│   ├── requirements.txt
│   ├── cay_nam_la.png
│   ├── cay_sau_2.png
│   ├── data/
│   │   ├── gia_nha.csv
│   │   └── khach_vay.csv
│   └── src/
│       ├── __init__.py
│       ├── feature_analysis.py
│       ├── model_evaluation.py
│       ├── regression_models.py
│       └── tree_utils.py
│
├── Lab6_SVM/                               # Lab 6 – SVM
│   ├── Lab6_SVM.ipynb
│   ├── hai_vang_trang.csv
│   ├── sinh_vien.csv
│   ├── sinh_vien_mo_rong.csv
│   ├── anh_sai_6.png
│   ├── anh_sai_18.png
│   ├── anh_sai_161.png
│   └── anh_sai_428.png
│
├── Lab7_Danh_Gia_Mo_Hinh/                  # Lab 7 – Đánh giá mô hình
│   ├── Lab7_Danh_Gia_Mo_Hinh.ipynb
│   ├── gia_nha.csv
│   ├── sinh_vien_bo_hoc.csv
│   └── roc.png
│
├── Lab8_KMeans/                            # Lab 8 – K-Means & DBSCAN
│   ├── Lab8_KMeans.ipynb
│   ├── hai_vang_trang.csv
│   ├── khach_hang.csv
│   ├── hoa_mau_sklearn_goc.png
│   ├── hoa_mau_sklearn_16_mau.png
│   ├── phong_canh_sklearn_goc.png
│   └── phong_canh_sklearn_16_mau.png
│
└── Lab9_MLP/                               # Lab 9 – MLP
    ├── Lab9_MLP.ipynb
    ├── gia_nha.csv
    ├── hai_vang_trang.csv
    ├── sinh_vien_mo_rong.csv
    ├── xor.csv
    └── toc_do_hoc.png
```

---

## 8. Cài đặt và chạy chương trình

### 8.1. Yêu cầu hệ thống

- **Hệ điều hành:** Windows / macOS / Linux.
- **Python:** khuyến nghị **Python 3.9 trở lên**.
- **Công cụ:** `git`, `pip`, Jupyter Notebook (hoặc VS Code có extension Jupyter); tài khoản Google nếu muốn chạy Lab 1 trên **Google Colab**.
- **Phần cứng:** CPU thông thường là đủ (không yêu cầu GPU), RAM từ 4 GB.

### 8.2. Tải mã nguồn

```bash
git clone https://github.com/huudong2204-source/Machine_Learning_VLU_NguyenHuuDong_2474802010087.git
cd Machine_Learning_VLU_NguyenHuuDong_2474802010087
```

### 8.3. Tạo môi trường ảo

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo trên **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

Trên **macOS / Linux**:

```bash
source .venv/bin/activate
```

> Nếu PowerShell chặn chạy script, có thể cho phép trong phiên hiện tại bằng lệnh `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 8.4. Cài đặt thư viện

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn scipy pillow jupyter
```

Riêng **Lab 5** có sẵn tệp phụ thuộc riêng (`numpy`, `pandas`, `matplotlib`, `scikit-learn`):

```bash
python -m pip install -r LAB5/requirements.txt
```

### 8.5. Khởi chạy các bài Lab

**a) Các notebook (Lab 1, 3, 4, 6, 7, 8, 9)**

Các notebook đọc CSV bằng **đường dẫn tương đối**, vì vậy thư mục làm việc phải là thư mục của chính Lab đó. Khi mở notebook bằng Jupyter, kernel mặc định lấy thư mục chứa notebook làm thư mục làm việc:

```bash
jupyter notebook
```

Hoặc mở trực tiếp từng notebook, ví dụ:

```bash
cd Lab7_Danh_Gia_Mo_Hinh
jupyter notebook Lab7_Danh_Gia_Mo_Hinh.ipynb
```

> **Lab 1 (Google Colab):** notebook `LAB1/lab1_Linear_Regression.ipynb` mount Google Drive ở cell đầu tiên và đọc dữ liệu từ `/content/drive/MyDrive/gia_nha.csv`. Khi chạy trên Colab, cần tải `gia_nha.csv` lên thư mục gốc của Google Drive. Khi chạy local, bỏ qua cell `from google.colab import drive` và thay đường dẫn `/content/drive/MyDrive/gia_nha.csv` (xuất hiện ở nhiều cell) bằng đường dẫn tới một tệp `gia_nha.csv` cục bộ, ví dụ sao chép từ `LAB4/gia_nha.csv` (cùng cấu trúc 60 dòng × 4 cột `dien_tich, so_phong, tuoi_nha, gia`).

**b) Lab 2 – các script Python**

Các script dùng đường dẫn `data/...` và `output/...`, nên **phải chạy từ thư mục `lab02/`**:

```bash
cd lab02
python code/bai1.py
python code/bai2.py
python code/bai3.py
python code/bai4.py
python code/bai5.py
python code/bai6.py
```

> `bai3.py` sẽ mở ảnh minh họa bằng Pillow và chờ người dùng nhấn **Enter** trong Terminal trước khi kết thúc.

**c) Lab 5 – dự án dạng module**

Chạy từ thư mục `LAB5/` để đọc đúng `data/*.csv` và import được package `src`:

```bash
cd LAB5
python Bai1.py
python Bai2.py
python Bai3.py
python Bai4.py
python Bai5.py
python Bai6.py
```

Hoặc chạy tuần tự cả 6 bài:

```bash
python main.py
```

---

## 9. Hướng dẫn sử dụng

**Bước 1 – Mở kho lưu trữ và kích hoạt môi trường ảo.**
Mở thư mục `Machine_Learning_VLU_NguyenHuuDong_2474802010087` bằng VS Code hoặc Terminal, kích hoạt `.venv` như mục 8.3.

**Bước 2 – Chọn bài Lab cần chạy.**
Tra bảng ở **Mục 3** để chọn Lab theo chủ đề (ví dụ: Lab 6 cho SVM, Lab 7 cho đánh giá mô hình).

**Bước 3 – Kiểm tra thư mục làm việc và tệp dữ liệu.**
Đảm bảo thư mục làm việc (`cwd`) là thư mục của Lab và các tệp `.csv` cần thiết nằm đúng vị trí (xem **Mục 7**). Với Lab 1, chuẩn bị `gia_nha.csv` trên Google Drive hoặc sửa đường dẫn như hướng dẫn ở mục 8.5.

**Bước 4 – Chạy tuần tự các cell hoặc script.**
Với notebook, chạy từ cell đầu tới cell cuối (**Run All**) vì nhiều cell dùng lại biến được tạo ở cell trước. Với Lab 2 và Lab 5, chạy lần lượt từng script hoặc `python main.py`.

**Bước 5 – Đọc chỉ số và bảng so sánh.**
Quan sát các chỉ số in ra (MAE, RMSE, R², Accuracy, Precision, Recall, F1, AUC, Inertia, Silhouette, ARI) và bảng so sánh giữa các mô hình / siêu tham số; đối chiếu kết quả tự cài đặt với `scikit-learn`.

**Bước 6 – Xem các biểu đồ đã lưu.**
Mở các tệp `.png` trong thư mục từng Lab (xem **Mục 13**) hoặc các biểu đồ hiển thị trực tiếp trong notebook.

---

## 10. Kết quả thực nghiệm và đánh giá

Phần này tổng hợp **số liệu thực tế** được trích từ output đã lưu trong các notebook. Mọi con số đều gắn với một cấu hình cụ thể (bộ dữ liệu, cách chia tập, `random_state`), nên chỉ có ý nghĩa so sánh **trong cùng một thí nghiệm**.

> **Lưu ý:** Các notebook **Lab 1, 3, 6, 7, 8, 9** có lưu sẵn output thực thi nên số liệu bên dưới được lấy trực tiếp từ đó. **Lab 2** và **Lab 5** là script `.py` không lưu kết quả console (Lab 5 chỉ có hai ảnh sơ đồ cây đã xuất), còn notebook **Lab 4** chưa lưu output; vì vậy README không nêu số liệu cho ba Lab này để tránh suy đoán. Số thập phân được giữ nguyên dạng dấu chấm như output của mã nguồn.

### 10.1. Kết quả thực nghiệm tiêu biểu

| Lab | Thí nghiệm | Kết quả chính |
|:---:|---|---|
| **1** | OLS tính tay vs `LinearRegression` (60 căn) | Trùng khớp: `w = 0.078367`, `b = 0.401752`; MSE toàn tập `0.1790`; dự đoán căn 80 m² ≈ `6.671` tỷ |
| **1** | `LinearRegression` 1 biến, test 12 căn | MAE `0.2578`, MSE `0.1392`, RMSE `0.3730`, R² `0.9622` |
| **1** | Gradient Descent + Z-score (`η = 0.1`) | MSE giảm từ `28.7437` (vòng 1) về `0.1790` (vòng 50), quy đổi ngược đúng bằng nghiệm OLS |
| **1** | Hồi quy 3 biến (`dien_tich`, `so_phong`, `tuoi_nha`) | R² test tăng từ `0.9622` lên `0.9761` |
| **3** | Bayes tính tay – xét nghiệm y tế (tỷ lệ bệnh nền 1%) | Xác suất mắc bệnh khi dương tính chỉ `0.5000` |
| **3** | `MultinomialNB(alpha=1.0)` lọc tin rác (75 tin test) | TN 45, FP 0, FN 4, TP 26 → Accuracy `0.9467`, Precision `1.0000`, Recall `0.8667` |
| **3** | Laplace smoothing (câu "trung thuong bai tap") | `alpha = 0`: cả hai điểm lớp bằng 0; `alpha = 1`: rác `7.32e-6` > thường `2.17e-6` → kết luận "rác" |
| **3** | `GaussianNB` vs `LogisticRegression` (`sinh_vien.csv`) | Cùng Accuracy `0.9000` |
| **6** | SVM tuyến tính trên 24 điểm `make_blobs` | 3 vectơ hỗ trợ, độ rộng lề `2.2126`; huấn luyện lại chỉ trên SV làm `f` lệch tối đa `0.0014` |
| **6** | `SVC()` RBF trên `sinh_vien_mo_rong.csv` | Test `0.60` (chưa chuẩn hóa) → `0.90` (có `StandardScaler`) |
| **6** | Hai vầng trăng (test, có chuẩn hóa) | Linear `0.8667`, Poly `0.8267`, **RBF `0.92`**, KNN(13) `0.9067` |
| **6** | `GridSearchCV` lưới thô / lưới mịn | Thô: `C=10, gamma=1`, CV `0.8711`; mịn: `C=30, gamma=1`, CV `0.8756`; test đều `0.92` |
| **6** | `load_digits` (450 ảnh test) | SVM RBF `0.9911` (sai 4/450), KNN `0.9867`, Logistic `0.9711` |
| **6** | Thời gian `fit`, 20 đặc trưng | n = 2.000: RBF `0.032 s` / Linear `0.0027 s`; n = 20.000: RBF `4.524 s` / Linear `0.0196 s` |
| **7** | `DummyClassifier` vs `LogisticRegression` (300 mẫu test, 30 ca bỏ học) | Dummy: Accuracy `0.90`, Recall `0` (phát hiện 0/30); Logistic: Accuracy `0.9467`, Precision `0.85`, Recall `0.5667`, F1 `0.68` (17/30) |
| **7** | Ngưỡng tối ưu F1 trên OOF (`t = 0.25`) | Test: Precision `0.6571`, Recall `0.7667`, F1 `0.7077` |
| **7** | Ngưỡng đảm bảo Recall ≥ 0.8 (`t = 0.17`) | Test: Recall `0.80`, Precision `0.5106`, F1 `0.6234` (47 cảnh báo cho 30 ca) |
| **7** | AUC của 5 mô hình | Logistic `0.945`, KNN `0.927`, Rừng `0.925`, SVM `0.900`, Cây `0.880` |
| **7** | `class_weight='balanced'` | Logistic: Recall `0.5667` → `0.8667` (Precision `0.85` → `0.4483`); SVM: Recall `0.50` → `0.8333`; Rừng: Recall `0.5667` → `0.40` |
| **7** | Một dự đoán giá nhà lệch thêm 5 tỷ | MAE `0.2185` → `0.5519`; RMSE `0.2700` → `1.4433`; R² `0.9759` → `0.3110` |
| **8** | Chọn K (khách hàng, 2 cột chuẩn hóa) | **K = 5**: Inertia `23.017`, Silhouette cao nhất `0.723`; thêm cột `tuoi` làm Silhouette giảm còn `0.481` |
| **8** | Silhouette tự tính vs thư viện | `0.7227055107668372` vs `0.7227055107668373` |
| **8** | `k-means++` vs `random` (50 seed, `n_init=1`) | `k-means++`: Inertia luôn `23.02` (50/50 lần đạt min); `random`: trung bình `53.29`, tối đa `204.05` (30/50 lần) |
| **8** | Lượng tử hóa màu ảnh `china.jpg` (96.615 màu gốc) | K = 4 / 16 / 64 → MAE mỗi kênh `17.41` / `7.98` / `4.54`; PNG 16 màu: `479.2 KiB` → `144.2 KiB` |
| **8** | Dữ liệu hai vầng trăng | K-Means (K = 2): ARI `0.247`; DBSCAN `eps` ∈ {0.2, 0.3, 0.4}: chỉ tìm được 1 cụm, ARI ≈ 0 |
| **9** | XOR: Logistic vs MLP (`lbfgs`) | Test: Logistic `0.45`; MLP 1 / 2 / 4 / 8 nơ-ron: `0.68` / `0.77` / `0.94` / `0.92` |
| **9** | Kích thước mạng & `alpha` (hai vầng trăng) | `(100,100), alpha=1e-5`: train `1.0`, test `0.7867`; `(100,100), alpha=1`: train `0.88`, test `0.9067` |
| **9** | Chuẩn hóa với `MLPClassifier((20,))` | Test `0.40` (đoán toàn lớp 0) → `0.90` khi có `StandardScaler` |
| **9** | `load_digits`: MLP & dừng sớm | MLP: test `0.9844`, 144 vòng; `early_stopping=True`: test `0.9578`, 44 vòng |
| **9** | `GridSearchCV` cấu trúc × `alpha` | Tốt nhất `(50,)`, `alpha=1`: CV `0.9785`, test `0.9822` (SVM cùng tập test: `0.9911`) |
| **9** | Hồi quy & ngoại suy tại 250 m² (tập học 37.6–115.9 m²) | `LinearRegression`: MAE `0.3123`, dự đoán `20.067`; `MLPRegressor`: MAE `0.505`, dự đoán `28.634` |

### 10.2. So sánh các thuật toán

| Thuật toán | Loại bài toán | Ưu điểm | Hạn chế | Quan sát trong kho lưu trữ |
|---|---|---|---|---|
| **Linear Regression** | Hồi quy | Có nghiệm giải tích, dễ diễn giải hệ số, huấn luyện nhanh | Chỉ mô hình hóa quan hệ tuyến tính; ngoại suy tuyến tính không đảm bảo đúng | R² test `0.9622` (1 biến), `0.9761` (3 biến) trên `gia_nha.csv` |
| **Logistic Regression** | Phân loại | Cho xác suất, điều chỉnh được ngưỡng, là baseline mạnh | Biên quyết định tuyến tính, thất bại với XOR | AUC `0.945` (cao nhất Lab 7); XOR test chỉ `0.45` |
| **Naive Bayes** | Phân loại | Rất nhanh, hợp với văn bản Bag-of-Words, ít dữ liệu vẫn chạy | Giả định độc lập mạnh; cần làm trơn để tránh xác suất 0 | Lọc tin rác Precision `1.0`, Recall `0.8667`; `GaussianNB` ngang Logistic (`0.90`) |
| **KNN** | Phân loại / Hồi quy | Phi tham số, dễ hiểu, biên quyết định linh hoạt | Nhạy với thang đo và đặc trưng nhiễu; dự đoán chậm khi dữ liệu lớn; không ngoại suy | KNN(13) test `0.9067` trên hai vầng trăng; `0.9867` trên `load_digits` (Lab 6) |
| **Decision Tree / Random Forest** | Phân loại / Hồi quy | Dễ diễn giải (cây), xử lý phi tuyến, có độ quan trọng đặc trưng; RF giảm phương sai | Cây đơn dễ quá khớp nếu không cắt tỉa; dự đoán hồi quy bị chặn trong miền giá trị đã học | AUC Rừng `0.925` vs Cây `0.880` (Lab 7); Lab 5 chưa lưu output số |
| **SVM** | Phân loại | Lề lớn, kernel RBF mạnh trên dữ liệu phi tuyến kích thước vừa | Cần chuẩn hóa và dò `C`, `gamma`; `SVC` kernel tăng thời gian nhanh theo số mẫu | Test `0.92` (hai vầng trăng), `0.9911` (`load_digits`); `fit` 20.000 mẫu `4.524 s` |
| **K-Means / DBSCAN** | Phân cụm | K-Means đơn giản, nhanh, diễn giải tâm cụm; DBSCAN phát hiện nhiễu, không cần chọn K | K-Means giả định cụm dạng cầu, nhạy khởi tạo và thang đo; DBSCAN nhạy với `eps` | Silhouette `0.723` (K = 5); hai vầng trăng: K-Means ARI `0.247`, DBSCAN chưa tách được |
| **MLP** | Phân loại / Hồi quy | Xấp xỉ quan hệ phi tuyến phức tạp, giải được XOR | Nhiều siêu tham số, dễ quá khớp, bắt buộc chuẩn hóa, ngoại suy khó lường | XOR test `0.94`; `load_digits` test `0.9844`; ngoại suy 250 m²: `28.634` |

### 10.3. Nhận xét

- **Chuẩn hóa dữ liệu là bước bắt buộc với mô hình dựa trên khoảng cách hoặc gradient.** Thêm `StandardScaler` đưa `SVC` RBF từ `0.60` lên `0.90` (Lab 6) và `MLPClassifier` từ `0.40` (đoán toàn một lớp) lên `0.90` (Lab 9) trên cùng `sinh_vien_mo_rong.csv`, nơi cột `chi_tieu` có thang đo hàng nghìn. Ở Lab 8, nhân `thu_nhap` lên 1000 lần làm kết quả phân cụm lệch hẳn (ARI so với bản chuẩn hóa chỉ `0.568`). Ở Lab 1, chuẩn hóa Z-score cho phép Gradient Descent dùng tốc độ học `0.1` và hội tụ về nghiệm OLS sau khoảng 50 vòng.
- **Accuracy không đủ tin cậy trên dữ liệu lệch lớp.** Mô hình luôn đoán "tiếp tục học" vẫn đạt Accuracy `0.90` nhưng bỏ sót toàn bộ 30 ca bỏ học. Chọn ngưỡng trên xác suất out-of-fold giúp cân bằng lại: ngưỡng `0.25` nâng F1 test từ `0.68` lên `0.7077`; ngưỡng `0.17` đạt Recall `0.80` nhưng phải đổi lại 47 cảnh báo. `class_weight='balanced'` tăng mạnh Recall cho Logistic (`0.8667`) và SVM (`0.8333`) với cái giá là Precision giảm, trong khi với Random Forest lại làm Recall giảm (`0.5667` → `0.40`), cho thấy trọng số lớp không phải giải pháp áp dụng máy móc cho mọi mô hình.
- **Giới hạn ngoại suy.** Với tập học chỉ trải từ 37.6 đến 115.9 m², tại 250 m² `LinearRegression` dự đoán `20.067` tỷ còn `MLPRegressor` dự đoán `28.634` tỷ (Lab 9): hai mô hình gần nhau trong miền dữ liệu nhưng tách xa khi ra ngoài miền. Về mặt cơ chế, KNN (trung bình `k` láng giềng) và cây / rừng (trung bình giá trị tại lá) chỉ có thể cho dự đoán trong khoảng giá trị đã thấy; Lab 4 và Lab 5 dựng đúng thí nghiệm này tại 150 m² và 250 m² nhưng chưa lưu output. Lab 1 cũng cảnh báo trực quan rằng dự đoán ngoài vùng dữ liệu không còn đáng tin.
- **Siêu tham số điều khiển trực tiếp mức quá khớp.** `gamma = 100` cho SVM RBF train `0.9422` nhưng test chỉ `0.8133`; MLP `(100, 100)` với `alpha = 1e-5` đạt train `1.0` nhưng test `0.7867`, tăng `alpha` lên `1` đưa test lên `0.9067`. Kernel đa thức bậc 2 và bậc 4 gần như thất bại trên hai vầng trăng (test `0.5067` và `0.48`), chỉ bậc 3 đạt `0.8267`. Dừng sớm giảm số vòng lặp từ 144 xuống 44 nhưng làm test giảm từ `0.9844` xuống `0.9578`.
- **Chi phí tính toán của `SVC` kernel tăng nhanh hơn tuyến tính theo số mẫu.** Khi số mẫu tăng 10 lần (2.000 → 20.000), thời gian `fit` của `SVC` RBF tăng khoảng 140 lần (`0.032 s` → `4.524 s`), còn `LinearSVC(dual=False)` chỉ tăng khoảng 7 lần (`0.0027 s` → `0.0196 s`). Cần lưu ý hai mô hình có loại biên quyết định khác nhau nên đây không phải so sánh hoàn toàn cân bằng.
- **Khởi tạo `k-means++` ổn định hơn hẳn `random`.** Qua 50 seed với `n_init=1`, `k-means++` luôn đạt Inertia nhỏ nhất `23.02`, còn `random` chỉ đạt 30/50 lần và có lần lên tới `204.05`. K-Means và DBSCAN (với các giá trị `eps` đã thử) đều chưa tách được hai vầng trăng, trong khi các mô hình có giám sát phi tuyến (SVM RBF `0.92`, KNN `0.9067`, MLP `0.9067`) làm tốt hơn mô hình tuyến tính (`0.8667`).
- **Tự cài đặt khớp với thư viện.** Nghiệm OLS tính tay trùng `LinearRegression`, Inertia K-Means tự tính bằng `8.525` như thư viện, Silhouette tự tính khớp `silhouette_score`, hàm `tu_danh_gia` vượt `np.allclose` với `sklearn.metrics`, và lan truyền tiến từ `coefs_` của MLP khớp `predict_proba` với sai lệch `0.0`. Điều này xác nhận việc hiểu đúng công thức trước khi dùng thư viện.

---

## 11. Hạn chế

- **Dữ liệu nhỏ và mang tính tổng hợp:** các tệp CSV chỉ từ 60 đến 1.200 dòng (ví dụ `gia_nha.csv` 60 dòng, `tin_nhan.csv` 300 câu với từ điển 40 từ), nên kết quả nhạy với cách chia tập và chưa phản ánh hiệu năng thực tế. Ở Lab 7, chỉ một dự đoán lệch 5 tỷ trên 15 mẫu test đã kéo R² từ `0.976` xuống `0.311`.
- **Lab 1 phụ thuộc Google Colab:** đường dẫn `/content/drive/MyDrive/gia_nha.csv` được hardcode ở nhiều cell và tệp `gia_nha.csv` không có trong thư mục `LAB1/`. Một số cell cuối dùng lại biến `w, b` đã bị ghi đè bởi các cell Gradient Descent chưa chuẩn hóa, nên R² một biến ở cell so sánh đa biến chỉ còn `0.9286` (thấp hơn nghiệm OLS).
- **Thiếu output đã lưu ở Lab 2, Lab 4, Lab 5:** các script `.py` của Lab 2 và Lab 5 không lưu kết quả console, notebook Lab 4 chưa lưu output, nên chưa thể đối chiếu số liệu trực tiếp từ kho lưu trữ.
- **Một số lỗi kỹ thuật nhỏ:**
  - Lab 2: `bai2.py` ghi vào `output/` mà không tạo thư mục trước; `bai3.py` lưu ảnh vào `data/` và chặn luồng bằng `input()`; `bai4.py` khẳng định khớp với `scikit-learn` nhưng không gọi hàm của thư viện để đối chiếu; Bài 3–6 chỉ dùng một đặc trưng `gio_on`.
  - Lab 3: `CountVectorizer` được `fit_transform` trên toàn bộ dữ liệu **trước** khi chia train/test (rò rỉ từ vựng của tập test); câu kiểm thử viết không dấu trong khi dữ liệu học có dấu; Naive Bayes thủ công nhân trực tiếp xác suất (chưa dùng log) nên dễ underflow với câu dài.
  - Lab 4: chuẩn hóa thủ công ở Cell 1 tính trên toàn bộ 120 dòng; Cell 4 hardcode `n_neighbors=13` thay vì dùng `k_toi_uu` từ Cell 3.
  - Lab 5: hàm `evaluate_best_feature_split` trong `src/tree_utils.py` chọn đúng cột và ngưỡng, nhưng giá trị trả về thứ tư là `base_gini - max_gain` (tức Gini sau chia) thay vì `max_gain`, nên dòng "Gini giảm" in ra chưa đúng ý nghĩa; `regression_models.py` gọi `predict` lẫn lộn giữa mảng NumPy và DataFrame (có thể phát sinh cảnh báo feature names).
  - Lab 6: Thực hành 4 và Bài tập 4 chạy `SVC()` trên hai vầng trăng không bọc `StandardScaler` (khác với Thực hành 3 và Bài tập 3).
  - Lab 8: cả ba giá trị `eps` ∈ {0.2, 0.3, 0.4} của DBSCAN đều gộp hai vầng trăng thành 1 cụm, chưa tìm được tham số tách thành công.
  - Lab 9: một số lần fit với `solver='lbfgs'` chạm giới hạn `max_iter=1000` trước khi hội tụ.
- **Phụ thuộc thư mục làm việc và trạng thái notebook:** mọi đường dẫn CSV / PNG đều tương đối nên phải đặt `cwd` riêng cho từng Lab; nhiều cell dùng lại biến toàn cục của cell trước nên không chạy độc lập được.
- **Tổ chức kho chưa đồng nhất:** tên thư mục không thống nhất (`LAB1`, `lab02`, `Lab3_Naive_Bayes`, `LAB4`, ...), các tệp CSV giống nhau bị sao chép ở nhiều thư mục, chưa có `requirements.txt` chung ở thư mục gốc.

---

## 12. Hướng phát triển

- **Chuẩn hóa cấu trúc kho:** thống nhất quy tắc đặt tên thư mục (ví dụ `Lab01_Linear_Regression`, ..., `Lab09_MLP`), gom dữ liệu dùng chung vào một thư mục `data/` ở gốc và đọc bằng `pathlib` theo vị trí tệp để không phụ thuộc `cwd`.
- **Bổ sung `requirements.txt` ở thư mục gốc** (ghi rõ phiên bản `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `pillow`, `jupyter`) để tái lập môi trường bằng một lệnh.
- **Làm Lab 1 tự chạy được ở local:** thêm `gia_nha.csv` vào `LAB1/`, tự phát hiện môi trường Colab trước khi mount Drive, và tách biến của OLS / Gradient Descent để tránh ghi đè `w, b`.
- **Sửa các lỗi kỹ thuật đã nêu:** đưa `CountVectorizer` vào `Pipeline` và chỉ `fit` trên tập train ở Lab 3, tính xác suất bằng tổng log; sửa giá trị trả về `max_gain` trong `src/tree_utils.py` của Lab 5; thêm `os.makedirs(..., exist_ok=True)` và bỏ `input()` chặn luồng ở Lab 2; dò lưới `eps` / `min_samples` rộng hơn cho DBSCAN ở Lab 8.
- **Lưu đầy đủ kết quả và kiểm thử:** chạy và lưu output cho notebook Lab 4, ghi log kết quả của Lab 2 / Lab 5 ra tệp; viết unit test (ví dụ `pytest`) cho các hàm tự cài đặt như Gini, Silhouette, ma trận nhầm lẫn, đối chiếu với `scikit-learn`.
- **Mở rộng thực nghiệm:** thử nghiệm trên bộ dữ liệu thực tế lớn hơn, dùng `Pipeline` + `GridSearchCV` thống nhất cho mọi mô hình, bổ sung các mô hình ensemble / boosting (Gradient Boosting, XGBoost, LightGBM) và các kỹ thuật xử lý lệch lớp như resampling, hiệu chỉnh xác suất (calibration).

---

## 13. Hình ảnh minh họa

### Lab 2 – Hàm Sigmoid

<p align="center">
  <img src="lab02/output/sigmoid.png" alt="Đồ thị hàm Sigmoid" width="560">
</p>
<p align="center"><em>Đồ thị hàm Sigmoid trên đoạn [-8, 8], đường tham chiếu y = 0.5 và z = 0 (<code>lab02/output/sigmoid.png</code>).</em></p>

### Lab 5 – Sơ đồ cây quyết định

<table>
  <tr>
    <td align="center" width="50%"><img src="LAB5/cay_nam_la.png" alt="Cây quyết định 5 lá" width="100%"></td>
    <td align="center" width="50%"><img src="LAB5/cay_sau_2.png" alt="Cây quyết định độ sâu 2" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><em>Cây quyết định 5 lá (<code>max_leaf_nodes=5</code>)</em></td>
    <td align="center"><em>Cây quyết định độ sâu 2 (<code>max_depth=2</code>)</em></td>
  </tr>
</table>

### Lab 6 – Các ảnh chữ số SVM RBF đoán sai

<table>
  <tr>
    <td align="center"><img src="Lab6_SVM/anh_sai_6.png" alt="Ảnh sai 6" width="96"></td>
    <td align="center"><img src="Lab6_SVM/anh_sai_18.png" alt="Ảnh sai 18" width="96"></td>
    <td align="center"><img src="Lab6_SVM/anh_sai_161.png" alt="Ảnh sai 161" width="96"></td>
    <td align="center"><img src="Lab6_SVM/anh_sai_428.png" alt="Ảnh sai 428" width="96"></td>
  </tr>
  <tr>
    <td align="center"><code>anh_sai_6.png</code></td>
    <td align="center"><code>anh_sai_18.png</code></td>
    <td align="center"><code>anh_sai_161.png</code></td>
    <td align="center"><code>anh_sai_428.png</code></td>
  </tr>
</table>

<p align="center"><em>4 ảnh chữ số 8×8 bị đoán sai trên 450 ảnh test của <code>load_digits</code>; các cặp (thật → đoán) gồm 4 → 8, 7 → 9, 8 → 1 và 9 → 3.</em></p>

### Lab 7 – Đường cong ROC tự dựng

<p align="center">
  <img src="Lab7_Danh_Gia_Mo_Hinh/roc.png" alt="Đường cong ROC" width="560">
</p>
<p align="center"><em>ROC trên tập kiểm tra: Logistic (AUC 0.945) và Rừng ngẫu nhiên (AUC 0.925) so với đường ngẫu nhiên.</em></p>

### Lab 8 – Lượng tử hóa màu ảnh bằng K-Means (16 màu)

<table>
  <tr>
    <td align="center" width="50%"><img src="Lab8_KMeans/phong_canh_sklearn_goc.png" alt="Ảnh phong cảnh gốc" width="100%"></td>
    <td align="center" width="50%"><img src="Lab8_KMeans/phong_canh_sklearn_16_mau.png" alt="Ảnh phong cảnh 16 màu" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><em>Phong cảnh gốc (479.2 KiB)</em></td>
    <td align="center"><em>Phong cảnh 16 màu (144.2 KiB)</em></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="Lab8_KMeans/hoa_mau_sklearn_goc.png" alt="Ảnh hoa gốc" width="100%"></td>
    <td align="center" width="50%"><img src="Lab8_KMeans/hoa_mau_sklearn_16_mau.png" alt="Ảnh hoa 16 màu" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><em>Ảnh hoa gốc (345.2 KiB)</em></td>
    <td align="center"><em>Ảnh hoa 16 màu (55.4 KiB)</em></td>
  </tr>
</table>

### Lab 9 – Ảnh hưởng của tốc độ học

<p align="center">
  <img src="Lab9_MLP/toc_do_hoc.png" alt="Đường cong loss theo tốc độ học" width="560">
</p>
<p align="center"><em>Đường cong loss (thang log) của MLP trên <code>load_digits</code> với <code>learning_rate_init</code> = 0.0001, 0.001, 0.01, 0.1.</em></p>

---

## 14. Thông tin sinh viên thực hiện

| Thông tin | Chi tiết |
|---|---|
| **Tên kho lưu trữ** | `Machine_Learning_VLU_NguyenHuuDong_2474802010087` |
| **Môn học** | Học máy và ứng dụng (Machine Learning) |
| **Sinh viên thực hiện** | Nguyễn Hữu Đồng |
| **Mã số sinh viên** | 2474802010087 |
| **Đơn vị** | Trường Đại học Văn Lang (VLU) |
| **Giảng viên hướng dẫn** | *(Bổ sung tên giảng viên hướng dẫn)* |
| **Năm học** | *(Bổ sung học kỳ / năm học)* |

---

## 15. Tài liệu tham khảo

- [Python Documentation](https://docs.python.org/3/)
- [NumPy Documentation](https://numpy.org/doc/stable/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Scikit-learn API Reference](https://scikit-learn.org/stable/api/index.html)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [Pillow Documentation](https://pillow.readthedocs.io/en/stable/)
- [Jupyter Documentation](https://docs.jupyter.org/en/latest/)
- [Google Colab](https://colab.research.google.com/)
- [GitHub Markdown Guide](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax)

---

<p align="center"><strong>MACHINE LEARNING VLU – 9 BÀI LAB THỰC HÀNH HỌC MÁY</strong></p>

<p align="center">Nguyễn Hữu Đồng (2474802010087) | Môn Học máy và ứng dụng | Trường Đại học Văn Lang (VLU)</p>
