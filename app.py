import traceback
from flask import Flask, request, jsonify
from catboost import CatBoostRegressor
import pandas as pd

app = Flask(__name__)

# 1. MEMUAT 8 MODEL 
print("Sedang memuat 8 model AI...")
try:
    models = {
        'harian': {
            'kemeja_pria': CatBoostRegressor().load_model("model_harian_kemeja_pria.cbm"),
            'blouse_wanita': CatBoostRegressor().load_model("model_harian_blouse_wanita.cbm"),
            'batik_sarimbit': CatBoostRegressor().load_model("model_harian_batik_sarimbit.cbm"),
            'kain_meteran': CatBoostRegressor().load_model("model_harian_kain_meteran.cbm")
        },
        'bulanan': {
            'kemeja_pria': CatBoostRegressor().load_model("model_bulanan_kemeja_pria.cbm"),
            'blouse_wanita': CatBoostRegressor().load_model("model_bulanan_blouse_wanita.cbm"),
            'batik_sarimbit': CatBoostRegressor().load_model("model_bulanan_batik_sarimbit.cbm"),
            'kain_meteran': CatBoostRegressor().load_model("model_bulanan_kain_meteran.cbm")
        }
    }
    print("Suksess! 8 Model siap digunakan.")
except Exception as e:
    print("Ada error saat memuat model:", str(e))

# 2. ENDPOINT PREDIKSI
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        jenis_waktu = data.get('jenis_waktu') # 'harian' atau 'bulanan'
        kategori = data.get('kategori')       # misal: 'kemeja_pria'
        
        model_terpilih = models[jenis_waktu][kategori]
        
        # Penamaan kolom promo dinamis
        promo_col = f"Promo_{kategori.split('_')[0].capitalize()}"

        if jenis_waktu == 'harian':
            input_data = pd.DataFrame([{
                'Bulan': int(data['bulan']),
                'Is_Weekend': int(data['is_weekend']),
                'Is_Gajian': int(data['is_gajian']),
                'Hari_Libur': int(data['hari_libur']),
                promo_col: int(data['status_promo']),
                f'{kategori.title()}_H_Min_1': float(data['h_min_1']),
                f'{kategori.title()}_H_Min_7': float(data['h_min_7'])
            }])
            
        elif jenis_waktu == 'bulanan':
            input_data = pd.DataFrame([{
                'Tahun': int(data['tahun']),
                'Bulan': int(data['bulan']),
                'Hari_Libur': int(data['hari_libur']),
                promo_col: int(data['status_promo']), 
                f'{kategori.title()}_B_Min_1': float(data['b_min_1']) 
            }])

        # Lakukan prediksi
        hasil_prediksi = model_terpilih.predict(input_data)[0]
        hasil_prediksi = max(0, hasil_prediksi) # Mencegah tebakan minus

        return jsonify({
            "status": "success",
            "jenis_waktu": jenis_waktu,
            "kategori": kategori,
            "prediksi": round(hasil_prediksi)
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)