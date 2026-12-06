import os
import traceback
from catboost import CatBoostRegressor
import pandas as pd
import gradio as gr
import spaces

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


@spaces.GPU
def jalankan_prediksi(model_terpilih, input_data):
    hasil = float(model_terpilih.predict(input_data)[0])
    return max(0.0, hasil)


def bangun_input_df(data: dict) -> tuple[str, str, pd.DataFrame]:
    jenis_waktu = data.get("jenis_waktu")
    kategori = data.get("kategori")

    if jenis_waktu not in models or kategori not in models[jenis_waktu]:
        raise ValueError("Kombinasi jenis_waktu atau kategori tidak valid.")

    promo_col = f"Promo_{kategori.split('_')[0].capitalize()}"
    fitur_prefix = kategori.title()

    if jenis_waktu == "harian":
        required_keys = ["bulan", "is_weekend", "is_gajian", "hari_libur", "status_promo", "h_min_1", "h_min_7"]
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise ValueError(f"Field kurang: {', '.join(missing)}")

        df = pd.DataFrame([{
            "Bulan": int(data["bulan"]),
            "Is_Weekend": int(data["is_weekend"]),
            "Is_Gajian": int(data["is_gajian"]),
            "Hari_Libur": int(data["hari_libur"]),
            promo_col: int(data["status_promo"]),
            f"{fitur_prefix}_H_Min_1": float(data["h_min_1"]),
            f"{fitur_prefix}_H_Min_7": float(data["h_min_7"]),
        }])
        return jenis_waktu, kategori, df

    elif jenis_waktu == "bulanan":
        required_keys = ["tahun", "bulan", "hari_libur", "status_promo", "b_min_1"]
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise ValueError(f"Field kurang: {', '.join(missing)}")

        df = pd.DataFrame([{
            "Tahun": int(data["tahun"]),
            "Bulan": int(data["bulan"]),
            "Hari_Libur": int(data["hari_libur"]),
            promo_col: int(data["status_promo"]),
            f"{fitur_prefix}_B_Min_1": float(data["b_min_1"]),
        }])
        return jenis_waktu, kategori, df

    raise ValueError("jenis_waktu harus 'harian' atau 'bulanan'.")


def prediksi_gradio(jenis_waktu, kategori, bulan, tahun, is_weekend, is_gajian, hari_libur, status_promo, lag_1, lag_7):
    if not models:
        return {"status": "error", "message": "Model belum berhasil dimuat."}
    try:
        payload = {
            "jenis_waktu": jenis_waktu,
            "kategori": kategori,
            "bulan": bulan,
            "tahun": tahun,
            "is_weekend": is_weekend,
            "is_gajian": is_gajian,
            "hari_libur": hari_libur,
            "status_promo": status_promo,
            "h_min_1": lag_1,
            "h_min_7": lag_7,
            "b_min_1": lag_1,
        }
        jw, kat, input_data = bangun_input_df(payload)
        hasil = jalankan_prediksi(models[jw][kat], input_data)
        return {
            "status": "success",
            "jenis_waktu": jw,
            "kategori": kat,
            "prediksi": round(hasil),
        }
    except Exception as e:
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


with gr.Blocks(title="CatBoost Sales Forecasting") as demo:
    gr.Markdown("## CatBoost Sales Forecasting (ZeroGPU)")
    with gr.Row():
        jenis_waktu_in = gr.Dropdown(["harian", "bulanan"], value="harian", label="Jenis Waktu")
        kategori_in = gr.Dropdown(
            ["kemeja_pria", "blouse_wanita", "batik_sarimbit", "kain_meteran"],
            value="kemeja_pria",
            label="Kategori",
        )
    with gr.Row():
        bulan_in = gr.Number(value=12, label="Bulan")
        tahun_in = gr.Number(value=2026, label="Tahun")
        hari_libur_in = gr.Number(value=0, label="Hari Libur")
        status_promo_in = gr.Number(value=0, label="Status Promo")
    with gr.Row():
        is_weekend_in = gr.Number(value=0, label="Is Weekend (Harian)")
        is_gajian_in = gr.Number(value=0, label="Is Gajian (Harian)")
        lag_1_in = gr.Number(value=10, label="Lag H-1 / B-1")
        lag_7_in = gr.Number(value=10, label="Lag H-7 (Harian)")

    btn = gr.Button("Prediksi")
    output_json = gr.JSON(label="Hasil Prediksi")

    btn.click(
        fn=prediksi_gradio,
        inputs=[
            jenis_waktu_in, kategori_in, bulan_in, tahun_in,
            is_weekend_in, is_gajian_in, hari_libur_in, status_promo_in,
            lag_1_in, lag_7_in,
        ],
        outputs=output_json,
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)