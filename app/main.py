from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
import requests
from io import StringIO
from datetime import datetime, timedelta

# ======================================================
# INIT FASTAPI
# ======================================================
app = FastAPI(
    title="API Prediksi Panen Jagung",
    description="Estimasi hasil panen jagung berbasis Random Forest",
    version="1.0"
)

# ======================================================
# LOAD MODEL & MEDIAN HASIL TRAINING
# ======================================================
try:
    model = joblib.load("models/model_final_panen2.pkl")
    median_umur_varietas = joblib.load("models/median_umur_varietas.pkl")
    median_mc_varietas = joblib.load("models/median_mc_varietas.pkl")
except Exception as e:
    raise RuntimeError(f"Gagal memuat model / median: {e}")

# ======================================================
# API KEY VISUAL CROSSING
# ======================================================
API_KEYS = [
    "29AQ6AH5AVMD7UN5TCMGR573Q", "C473F76APVU2Q7QBZKJ6XGQRY",
    "D92P6UGQL4KKJGMDPH267JXLX", "QUPMYJB5HDV7348MK6WYSZSUD",
    "NH2JJBMDC9BDUY9EA5R62Q6AJ", "XYZKQL6UM3XY4A4WGWDKCZHEQ",
    "K7ARJQBXS5W2VZFGZN2YFXQY4", "J59K4244JU339YVHKABKFUL2P",
    "LUMTXSCMZA528GJH25AGXAFUY", "A9S6N4G2GBJCCQ6XGHZ336NFA",
    "QN4RDBT749AMEEDNJG9X7XW3R", "LSFJFGGUNGXXEDWRF5DXAZNDL",
]

# ======================================================
# SCHEMA REQUEST (INPUT USER)
# ======================================================
class PredictRequest(BaseModel):
    tanggal_tanam: str          # "2026-01-14"
    varietas_jagung: str        # "SAGE 5"
    luas_lahan: float           # ha
    kabupaten: str
    kecamatan: str
    desa: str

# ======================================================
# FUNGSI AMBIL CUACA
# ======================================================
def ambil_cuaca(kabupaten, kecamatan, desa, tanggal_tanam, tanggal_panen):
    lokasi = f"{desa},{kecamatan},{kabupaten}"

    for key in API_KEYS:
        url = (
            f"https://weather.visualcrossing.com/VisualCrossingWebServices/"
            f"rest/services/timeline/{lokasi}/{tanggal_tanam}/{tanggal_panen}"
            f"?unitGroup=metric&include=days&contentType=csv"
            f"&elements=temp,precip&key={key}"
        )
        try:
            response = requests.get(url, timeout=10)
            if response.ok:
                df_weather = pd.read_csv(StringIO(response.text))
                if not df_weather.empty:
                    return (
                        float(df_weather["precip"].mean()),
                        float(df_weather["temp"].mean())
                    )
        except:
            continue

    raise HTTPException(
        status_code=500,
        detail="Gagal mengambil data cuaca dari Visual Crossing"
    )

# ======================================================
# ENDPOINT PREDIKSI
# ======================================================
@app.post("/predict")
def predict_panen(data: PredictRequest):

    # --- Ambil umur & MC dari hasil training
    umur_tanaman = median_umur_varietas.get(data.varietas_jagung)
    mc_varietas = median_mc_varietas.get(data.varietas_jagung)

    if umur_tanaman is None or mc_varietas is None:
        raise HTTPException(
            status_code=400,
            detail=f"Varietas '{data.varietas_jagung}' tidak ditemukan pada data training"
        )

    # --- Hitung tanggal panen
    tgl_tanam = datetime.strptime(data.tanggal_tanam, "%Y-%m-%d")
    tgl_panen = tgl_tanam + timedelta(days=int(umur_tanaman))

    # --- Ambil cuaca
    curah_hujan, suhu = ambil_cuaca(
        data.kabupaten,
        data.kecamatan,
        data.desa,
        data.tanggal_tanam,
        tgl_panen.strftime("%Y-%m-%d")
    )

    # --- Data input model
    df = pd.DataFrame([{
        "Luas Lahan (ha)": data.luas_lahan,
        "Varietas Jagung": data.varietas_jagung,
        "Curah Hujan (mm)": curah_hujan,
        "Suhu (C)": suhu,
        "Umur Tanaman": umur_tanaman,
        "MC (%)": mc_varietas,
        "Kabupaten": data.kabupaten,
        "Kecamatan": data.kecamatan
    }])

    # --- Feature engineering (IDENTIK DENGAN TRAIN)
    df["Segment_Lahan"] = np.where(
        df["Luas Lahan (ha)"] <= 0.5,
        "Lahan Kecil",
        "Lahan Besar"
    )
    df["Hujan_x_Suhu"] = df["Curah Hujan (mm)"] * df["Suhu (C)"]
    df["Lahan_x_Umur"] = df["Luas Lahan (ha)"] * df["Umur Tanaman"]

    # --- Prediksi (LOG → KG)
    prediksi_log = model.predict(df)[0]
    hasil_prediksi = float(np.expm1(prediksi_log))

    # --- Response API
    
    segment_lahan = (
    "Lahan Kecil" if data.luas_lahan <= 0.5 else "Lahan Besar"
)

    return {
        "tanggal_tanam": data.tanggal_tanam,
        "tanggal_panen": tgl_panen.strftime("%Y-%m-%d"),
        "varietas": data.varietas_jagung,
        "segment_lahan": segment_lahan,
        "luas_lahan_ha": data.luas_lahan,
        "curah_hujan_mm": round(curah_hujan, 2),
        "suhu_c": round(suhu, 2),
        "umur_tanaman_hari": umur_tanaman,
        "mc_persen": mc_varietas,
        "prediksi_panen_kg": round(hasil_prediksi, 2),
        "produktivitas_kg_ha": round(
            hasil_prediksi / data.luas_lahan, 2
        )
    }
