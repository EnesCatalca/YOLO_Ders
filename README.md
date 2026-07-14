# YOLO ile Nesne Tespiti

OpenCV'nin DNN modülünü kullanarak YOLO tabanlı nesne tespiti çalışmaları. Hazır (pretrained) YOLOv3 modeliyle resim, video ve Android kamera üzerinde tespit örnekleri ile Boston Dynamics **Spot** robotunu tanımak için sıfırdan eğitilmiş özel bir YOLOv4 modeli içerir.

## Proje Yapısı

```
YOLO/
├── pretrained_model/                  # YOLOv3 cfg dosyası (weights ayrıca indirilmeli)
├── yolo_pretrained_image/             # Resim üzerinde nesne tespiti (NMS'li ve NMS'siz)
├── yolo_pretrained_video/             # Video üzerinde nesne tespiti
├── yolo_pretrained_android_camera/    # Android telefon kamerasıyla canlı tespit
└── custom_yolo_model/                 # Özel eğitilmiş Spot tespit modeli
    ├── spot_yolo_video.py             # Spot tespiti (video)
    ├── spot_yolov4.cfg                # Eğitimde kullanılan YOLOv4 config
    ├── spot_data/                     # 800 görüntülük etiketli eğitim veri seti
    └── code/tojpg.py                  # Veri seti için PNG → JPG dönüştürücü
```

## Kurulum

```bash
pip install -r requirements.txt
```

### Model ağırlıkları (weights)

GitHub'ın 100 MB dosya limitinden dolayı `.weights` dosyaları bu repoya dahil değildir.

- **YOLOv3 (pretrained):** [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) dosyasını indirip `pretrained_model/` klasörüne koyun.
- **Spot modeli (custom):** `spot_yolov4.cfg` ve `spot_data/` veri setiyle kendiniz eğitebilirsiniz (aşağıya bakın).

## Kullanım

Tüm scriptler repo kök dizininden çalıştırılır:

```bash
# Resim üzerinde tespit
python yolo_pretrained_image/yolo_pretrained_image.py

# Resim üzerinde tespit (Non-Maximum Suppression ile)
python yolo_pretrained_image/yolo_pretrained_image_nms.py

# Video üzerinde tespit ('q' ile çıkılır)
python yolo_pretrained_video/yolo_pretrained_video.py

# Android kamera ile canlı tespit (ESC ile çıkılır)
python yolo_pretrained_android_camera/yolo_pretrained_android_camera.py

# Özel Spot modeli ile video üzerinde tespit ('q' ile çıkılır)
python custom_yolo_model/spot_yolo_video.py
```

### Android kamera

Telefona **IP Webcam** uygulamasını kurun, telefon ve bilgisayar aynı ağdayken uygulamayı başlatın. Script içindeki `url` değişkenini uygulamanın gösterdiği IP adresiyle güncelleyin:

```python
url = "http://<TELEFON_IP>:8080/shot.jpg"
```

## Özel Model: Spot Tespiti

`custom_yolo_model/` altındaki model, Boston Dynamics Spot robotunu tanımak için 800 etiketli görüntüyle [darknet](https://github.com/AlexeyAB/darknet) kullanılarak YOLOv4 mimarisinde eğitilmiştir.

Modeli kendiniz eğitmek için:

1. Darknet'i klonlayıp derleyin:
   ```bash
   git clone https://github.com/AlexeyAB/darknet
   ```
2. `spot_yolov4.cfg` dosyasını ve `spot_data/` klasörünü darknet klasörünün içine kopyalayın.
3. [yolov4.conv.137](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137) ön-eğitim ağırlıklarını darknet klasörüne indirin.
4. Eğitimi başlatın:
   ```bash
   ./darknet detector train spot_data/spot.data spot_yolov4.cfg yolov4.conv.137
   ```

Eğitim tamamlandığında oluşan `spot_yolov4_best.weights` dosyasını `custom_yolo_model/` klasörüne koyup `spot_yolo_video.py` ile test edebilirsiniz.

## Gereksinimler

- Python 3.x
- OpenCV (opencv-python)
- NumPy
- Requests (Android kamera örneği için)
