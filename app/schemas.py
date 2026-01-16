from pydantic import BaseModel
from datetime import date

class PrediksiRequest(BaseModel):
    tanggal_tanam: date
    varietas_jagung: str
    luas_lahan: float
    kabupaten: str
    kecamatan: str
    desa: str
