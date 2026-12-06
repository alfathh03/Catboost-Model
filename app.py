import os
import traceback
from flask import Flask, request, jsonify
from catboost import CatBoostRegressor
import pandas as pd

app = Flask(__name__)

# 1. MEMUAT 8 MODEL
print("Sedang memuat 8 model AI...")
models = {}
try:
    models = {
        "harian": {
            "kemeja_pria": CatBoostRegressor().load_model("model_harian_kemeja_pria.cbm"),
            "blouse_wanita": CatBoostRegressor().load_model("model_harian_blouse_wanita.cbm"),
            "batik_sarimbit": CatBoostRegressor().load_model("model_harian_batik_sarimbit.cbm"),
            "kain_meteran": CatBoostRegressor().load_model("model_harian_kain_meteran.cbm"),
        },
        "bulanan": {
            "kemeja_pria": CatBoostRegressor().load_model("model_bulanan_kemeja_pria.cbm"),
            "blouse_wanita": CatBoostRegressor().load_model("model_bulanan_blouse_wanita.cbm"),
            "batik_sarimbit": CatBoostRegressor().load_model("model_bulanan_batik_sarimbit.cbm"),
            "kain_meteran": CatBoostRegressor().load_model("model_bulanan_kain_meteran.cbm"),
        },
    }
    print("Sukses! 8 Model siap digunakan.")
except Exception as e:
    print("Ada error saat memuat model:", str(e))
    traceback.print_exc()


@app.route("/", methods=["GET"])
def health():
    loaded = bool(models)
    return jsonify({
        "status": "ok" if loaded else "error",
        "models_loaded": loaded,
    }), (200 if loaded else 500)


# 2. ENDPOINT PREDIKSI
@app.route("/predict", methods=["POST"])
def predict():
    if not models:
        return jsonify({"status": "error", "message": "Model belum berhasil dimuat."}), 500

    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"status": "error", "message": "Payload JSON tidak valid."}), 400

        jenis_waktu = data.get("jenis_waktu")  # 'harian' atau 'bulanan'
        kategori = data.get("kategori")        # misal: 'kemeja_pria'

        if jenis_waktu not in models or kategori not in models[jenis_waktu]:
            return jsonify({
                "status": "error",
                "message": "Kombinasi jenis_waktu atau kategori tidak valid."
            }), 400

        model_terpilih = models[jenis_waktu][kategori]

        # Penamaan kolom promo & lag (pastikan huruf besar/kecil sesuai saat training)
        promo_col = f"Promo_{kategori.split('_')[0].capitalize()}"
        fitur_prefix = kategori.capitalize()  # ubah ke .title() jika saat training 'Kemeja_Pria'

        if jenis_waktu == "harian":
            required_keys = ["bulan", "is_weekend", "is_gajian", "hari_libur", "status_promo", "h_min_1", "h_min_7"]
            missing = [k for k in required_keys if k not in data]
            if missing:
                return jsonify({"status": "error", "message": f"Field kurang: {', '.join(missing)}"}), 400

            input_data = pd.DataFrame([{
                "Bulan": int(data["bulan"]),
                "Is_Weekend": int(data["is_weekend"]),
                "Is_Gajian": int(data["is_gajian"]),
                "Hari_Libur": int(data["hari_libur"]),
                promo_col: int(data["status_promo"]),
                f"{fitur_prefix}_H_Min_1": float(data["h_min_1"]),
                f"{fitur_prefix}_H_Min_7": float(data["h_min_7"]),
            }])

        elif jenis_waktu == "bulanan":
            required_keys = ["tahun", "bulan", "hari_libur", "status_promo", "b_min_1"]
            missing = [k for k in required_keys if k not in data]
            if missing:
                return jsonify({"status": "error", "message": f"Field kurang: {', '.join(missing)}"}), 400

            input_data = pd.DataFrame([{
                "Tahun": int(data["tahun"]),
                "Bulan": int(data["bulan"]),
                "Hari_Libur": int(data["hari_libur"]),
                promo_col: int(data["status_promo"]),
                f"{fitur_prefix}_B_Min_1": float(data["b_min_1"]),
            }])

        hasil_prediksi = float(model_terpilih.predict(input_data)[0])
        hasil_prediksi = max(0.0, hasil_prediksi)

        return jsonify({
            "status": "success",
            "jenis_waktu": jenis_waktu,
            "kategori": kategori,
            "prediksi": round(hasil_prediksi),
        })

    except (ValueError, TypeError) as e:
        return jsonify({"status": "error", "message": f"Tipe data input tidak sesuai: {str(e)}"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)