import requests
import pandas as pd
from io import StringIO


def ambil_cuaca(kabupaten, kecamatan, desa, tgl_tanam, tgl_panen):
    lokasi = f"{desa},{kecamatan},{kabupaten}"

    for key in API_KEYS:
        url = (
            f"https://weather.visualcrossing.com/VisualCrossingWebServices/"
            f"rest/services/timeline/{lokasi}/{tgl_tanam}/{tgl_panen}"
            f"?unitGroup=metric&include=days&contentType=csv"
            f"&elements=temp,precip&key={key}"
        )

        try:
            r = requests.get(url, timeout=10)
            if r.ok:
                df = pd.read_csv(StringIO(r.text))
                if not df.empty:
                    return float(df["precip"].mean()), float(df["temp"].mean())
        except:
            continue

    raise Exception("Gagal mengambil data cuaca")
