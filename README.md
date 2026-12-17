# CALIFORA — California Housing Intelligence

Project UAS Machine Learning: aplikasi web Streamlit untuk EDA, preprocessing, perbandingan model regresi, evaluasi metrik, dan prediksi median harga rumah.

**Disusun oleh: Hasria**

## Fitur aplikasi
- Overview dashboard dengan ringkasan dataset dan model.
- EDA: preview data, tipe data, missing values, statistik deskriptif, histogram, boxplot, correlation heatmap, dan sebaran geografis.
- Preprocessing: feature engineering, imputasi median, one-hot encoding, dan scaling untuk model yang memerlukan.
- Perbandingan Linear Regression, Decision Tree Regressor, dan Random Forest Regressor.
- Evaluasi MAE, RMSE, dan R² pada data testing.
- Form prediksi interaktif.

## Dataset
Aplikasi memuat California Housing Prices CSV dari repositori publik GitHub ketika pertama dijalankan: https://github.com/parmarshashank/California-Housing-Prices/blob/master/datasets/housing/housing.csv. Koneksi internet diperlukan saat memuat dataset. File CSV tidak disertakan agar ZIP tetap ringan dan sumber data tetap jelas.

## Menjalankan di laptop
1. Ekstrak ZIP.
2. Buka folder project di VS Code.
3. Buat virtual environment (opsional tetapi disarankan):
   ```bash
   python -m venv .venv
   ```
4. Aktifkan environment:
   - Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
   - Windows CMD: `.venv\\Scripts\\activate.bat`
5. Install library:
   ```bash
   pip install -r requirements.txt
   ```
6. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
7. Browser akan membuka alamat lokal Streamlit (umumnya `http://localhost:8501`).

## Deployment
Ikuti `DEPLOYMENT_GUIDE.md` untuk mengunggah project ke GitHub dan menerbitkannya melalui Streamlit Community Cloud.

## Catatan metodologi
Target `median_house_value` merupakan nilai numerik kontinu sehingga masalah ini adalah **regresi**. Oleh sebab itu, metrik yang digunakan adalah MAE, RMSE, dan R². Preprocessing yang mempelajari parameter data diletakkan di dalam Scikit-learn Pipeline dan hanya di-fit pada data training untuk menghindari data leakage.
