import cv2
import numpy as np


img = cv2.imread("yolo_pretrained_image/images/people.jpg")
#print(img)

img_width = img.shape[1]
img_height = img.shape[0]

img_blob = cv2.dnn.blobFromImage(img, 1 / 255, (416, 416), swapRB=True, crop=False) #blop: 4 boyutlu bir tensordur. 1/255: normalize etmek için, (416, 416): boyutlandırmak için, swapRB=True: BGR'yi RGB'ye çevirmek için, crop=False: kırpmak istemediğimiz için

labels = [  "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
            "trafficlight","firehydrant","stopsign","parkingmeter","bench","bird","cat",
            "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
            "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard", "sportsball",
            "kite","baseballbat","baseballglove","skateboard","surfboard","tennisracket",
            "bottle","wineglass","cup","fork","knife","spoon","bowl","banana","apple",
            "sandwich","orange","broccoli","carrot","hotdog","pizza","donut","cake","chair",
            "sofa","pottedplant","bed","diningtable","toilet","tvmonitor","Laptop","mouse",
            "remote","keyboard","cellphone","microwave","oven","toaster","sink","refrigerator",
            "book","clock","vase","scissors","teddybear","hairdrier","toothbrush"]


colors = ["0,255,0", "0,0,255", "255,0,0", "255,255,0", "0,255,255"]
colors = [np.array(color.split(","), dtype=int) for color in colors]
color = np.array(colors)
color = np.tile(color, (18, 1)) # 18 tane renk oluşturmak için

model = cv2.dnn.readNetFromDarknet("pretrained_model/yolov3.cfg", "pretrained_model/yolov3.weights") # cfg: modelin yapısını tanımlar, weights: modelin eğitilmiş ağırlıklarını içerir
layers = model.getLayerNames()
output_layer = [layers[layer - 1] for layer in model.getUnconnectedOutLayers()] # modelin çıkış katmanlarını alır

model.setInput(img_blob) # modelin girişine blob'u verir
detection_layers = model.forward(output_layer) # modelin çıkış katmanlarını çalıştırır ve sonuçları alır

for detection_layer in detection_layers:
    for object_detection in detection_layer:
        scores = object_detection[5:] # 5. indexten sonra sınıf skorları gelir
        predicted_id = np.argmax(scores) # en yüksek skoru olan sınıfın id'sini alır
        confidence = scores[predicted_id] # en yüksek skoru alır

        if confidence > 0.30: # güven skoru 0.30'den büyükse
            label = labels[predicted_id] # sınıf etiketini alır
            bounding_box = object_detection[0:4] * np.array([img_width, img_height, img_width, img_height]) # object_detection[0:4]: x, y, w, h değerlerini alır ve img_width ve img_height ile çarparak gerçek boyutlarını bulur
            (box_center_x, box_center_y, box_width, box_height) = bounding_box.astype("int") # bounding_box değerlerini int'e çevirir

            start_x = int(box_center_x - (box_width / 2)) # x koordinatını bulur
            start_y = int(box_center_y - (box_height / 2)) # y koordinatını bulur
            
            end_x = int(box_center_x + (box_width / 2)) # x koordinatını bulur
            end_y = int(box_center_y + (box_height / 2)) # y koordinatını bulur


            label = "{}: {:.2f}%".format(label, confidence * 100) # sınıf etiketini ve güven skorunu yazdırır
            print("Predicted object: {}".format(label)) # tahmin edilen nesneyi yazdırır

            box_color = color[predicted_id] # sınıfın rengini alır
            box_color = [int(c) for c in box_color] # rengi int'e çevirir

            cv2.rectangle(img, (start_x, start_y), (end_x, end_y), box_color, 1) # dikdörtgen çizer
            cv2.putText(img, label, (start_x, start_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1) # sınıf etiketini yazar       

cv2.imshow("Detection Window", img) # resmi gösterir
cv2.waitKey(0) # herhangi bir tuşa basılmasını bekler