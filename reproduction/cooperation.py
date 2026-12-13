"""Write data relative to this package."""
from pathlib import Path
import json
import numpy as np
DIR=Path(__file__).resolve().parent/'results'
DIR.mkdir(parents=True,exist_ok=True)
def save(tag,data):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        return x.item()
    (DIR/(tag+'.json')).write_text(json.dumps(data,default=convert,allow_nan=False,indent=2),encoding='utf-8')
