# Smart Traffic Light Control System (OpenCV + K-Means)

A real-time traffic management system that uses OpenCV for vehicle detection and K-Means clustering to dynamically adjust traffic signal timings based on lane-wise vehicle density.

---

## 🚀 Features
- Vehicle detection using background subtraction and contour filtering  
- Lane-wise segmentation with count and occupancy measurement  
- Density classification (low/medium/high) using K-Means  
- Dynamic green signal timing based on traffic density  
- Live visualization (signals, lanes, counts, FPS)  
- Optional CSV logging for analysis  

---

## 📁 Project Structure
- `config.py` – Configuration settings  
- `vehicle_detector.py` – Vehicle detection & lane analysis  
- `cluster_manager.py` – Clustering & density mapping  
- `traffic_light.py` – Signal control, UI overlay, logging  
- `main.py` – Sample clustering (not part of runtime)  

---

## 🛠️ Requirements
- Python 3.11+

### Dependencies
- opencv-python  
- numpy  
- pandas  
- scikit-learn  
- imutils  

---

## ⚙️ Installation

### Using uv (recommended)
```bash
uv sync

pip install -r <(python - <<PY
import tomllib
data = tomllib.load(open('pyproject.toml','rb'))
print('\n'.join(data['project']['dependencies']))
PY
)

python traffic_light.py