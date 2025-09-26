from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

mushroom_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

categories = {
    "cap_shape": ['x', 's', 'f', 'k', 'c'],
    "cap_surface": ['s', 'y', 'g'],
    "cap_color": ['n', 'y', 'w', 'g', 'e', 'p', 'r'],
    "bruises": ['t', 'f'],
    "odor": ['p', 'a', 'l', 'n', 'f', 'c', 'y', 's'],
    "gill_attachment": ['f'],
    "gill_spacing": ['w'],
    "gill_size": ['n'],
    "gill_color": ['e', 'g', 'k', 'n', 'o', 'p', 'r', 'u', 'w', 'y'],
    "stalk_shape": ['t'],
    "stalk_root": ['c', 'e', 'r'],
    "stalk_surface_above_ring": ['k', 's', 'y'],
    "stalk_surface_below_ring": ['k', 's', 'y'],
    "stalk_color_above_ring": ['c', 'e', 'g', 'n', 'o', 'p', 'w', 'y'],
    "stalk_color_below_ring": ['c', 'e', 'g', 'n', 'o', 'p', 'w', 'y'],
    "veil_type": ['p'],
    "veil_color": ['o', 'w', 'y'],
    "ring_number": ['o', 't'],
    "ring_type": ['f', 'l', 'n', 'p'],
    "spore_print_color": ['h', 'k', 'n', 'o', 'r', 'u', 'w', 'y'],
    "population": ['c', 'n', 's', 'v', 'y'],
    "habitat": ['g', 'l', 'm', 'p', 'u', 'w']
}


class Mushrooms(BaseModel):
    cap_shape:  str
    cap_surface:str
    cap_color:str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_type: str
    veil_color: str
    ring_number:str
    ring_type:str
    spore_print_color: str
    population: str
    habitat: str

@mushroom_app.post("/predict")
async def mushrooms(rooms: Mushrooms):
    data_dict = rooms.dict()
    features = []

    for feature_name, possible_values in categories.items():
        value = data_dict.get(feature_name)
        one_hot = [1 if value == v else 0 for v in possible_values]
        features.extend(one_hot)

    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    return {"ответ": bool(pred)}

if __name__ == "__main__":
    uvicorn.run(mushroom_app, host='127.0.0.1', port=8000)