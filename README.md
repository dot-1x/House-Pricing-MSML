# Prediksi Harga Rumah

MLflow Project melatih ulang `GradientBoostingRegressor` dengan parameter hasil tuning K2. Model serving menggabungkan encoder K1 dengan regressor dan menerima 14 fitur rumah sebelum encoding, termasuk `city` dan `statezip`.

## Jalankan MLflow Project

Di Python 3.12, dari root repo:

```bash
python -m pip install -r MLProject/requirements.txt
mlflow run MLProject --env-manager local --experiment-name "K3 - Prediksi Harga Rumah"
```

Manifest juga mendukung `mlflow run MLProject --env-manager conda` jika Conda tersedia. Run menyimpan model, parameter, serta MAE, RMSE, dan R² untuk data validasi dan test.

## GitHub Actions dan Docker Hub

Workflow berjalan saat project berubah di `main` atau saat dipicu manual. Setiap run menyimpan model dan metrik di branch `artifacts`, pada direktori `runs/<commit>/<mlflow-run-id>/`. File `run.json` menghubungkan artefak ke commit dan run GitHub Actions.

Untuk publikasi Docker Hub, simpan `DOCKERHUB_USERNAME` sebagai variabel atau secret Actions. Simpan token dengan izin tulis ke repo publik `house-pricing-msml` sebagai secret `DOCKERHUB_TOKEN`. Workflow membangun image dengan `mlflow models build-docker`, push dengan tag commit, lalu menarik image berdasarkan digest. Run membandingkan prediksi dari `/invocations` dengan prediksi model di branch `artifacts` menggunakan payload yang sama.
