import cv2
import numpy as np


# Test etmek istediğiniz videonun yolunu buraya yazın (webcam için 0 kullanın)
cap = cv2.VideoCapture(r"custom_yolo_model\videos\spot_test.mp4")

# Eğitilmiş modelin sınıf isimleri (spot.names dosyasındaki sırayla)
labels = ["Spot | Boston Dynamics"]

colors = ["0,255,0", "0,0,255", "255,0,0", "255,255,0", "0,255,255"]
colors = [np.array(color.split(","), dtype=int) for color in colors]
color = np.array(colors)
color = np.tile(color, (18, 1))

# Model bir kere, döngü DIŞINDA yüklenir (her frame'de yüklemek çok yavaşlatır)
model = cv2.dnn.readNetFromDarknet(
    r"custom_yolo_model\spot_yolov4.cfg",
    r"custom_yolo_model\spot_yolov4_best.weights"
)
layers = model.getLayerNames()
output_layer = [layers[layer - 1] for layer in model.getUnconnectedOutLayers()]

INPUT_SIZE = 416      # 416 yerine 320: ~%40 daha hızlı, doğrulukta küçük kayıp (32'nin katı olmalı)
DETECT_EVERY = 3      # tespit her 3 frame'de bir çalışır, aradaki frame'lerde son kutular çizilir
frame_count = 0
last_detections = []  # (start_x, start_y, end_x, end_y, label, box_color)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_width = frame.shape[1]
    frame_height = frame.shape[0]

    frame_count += 1
    if (frame_count - 1) % DETECT_EVERY != 0:
        # Bu frame'de tespit çalıştırma, son tespitleri çizip geç
        for (start_x, start_y, end_x, end_y, label, box_color) in last_detections:
            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), box_color, 2)
            cv2.putText(frame, label, (start_x, start_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
        cv2.imshow("Detection Window", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    frame_blob = cv2.dnn.blobFromImage(frame, 1 / 255, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False)

    model.setInput(frame_blob)
    detection_layers = model.forward(output_layer)

    ############## NON-MAXIMUM SUPPRESSION - OPERATION 1 ######
    ids_list = []
    boxes_list = []
    confidences_list = []
    #### END OF OPERATION 1 ####

    for detection_layer in detection_layers:
        for object_detection in detection_layer:
            scores = object_detection[5:]
            predicted_id = np.argmax(scores)
            confidence = scores[predicted_id]

            if confidence > 0.30:
                label = labels[predicted_id]
                bounding_box = object_detection[0:4] * np.array([frame_width, frame_height, frame_width, frame_height])
                (box_center_x, box_center_y, box_width, box_height) = bounding_box.astype("int")

                start_x = int(box_center_x - (box_width / 2))
                start_y = int(box_center_y - (box_height / 2))

                ############## NON-MAXIMUM SUPPRESSION - OPERATION 2 ######
                ids_list.append(predicted_id)
                confidences_list.append(float(confidence))
                boxes_list.append([start_x, start_y, int(box_width), int(box_height)])
                ####### END OF OPERATION 2 ######

    ############## NON-MAXIMUM SUPPRESSION - OPERATION 3 ######
    max_ids = cv2.dnn.NMSBoxes(boxes_list, confidences_list, 0.5, 0.4)

    last_detections = []
    for max_id in np.array(max_ids).flatten():
        max_class_id = max_id
        box = boxes_list[max_class_id]
        start_x = box[0]
        start_y = box[1]
        box_width = box[2]
        box_height = box[3]

        predicted_id = ids_list[max_class_id]
        label = labels[predicted_id]
        confidence = confidences_list[max_class_id]
        ####### END OF OPERATION 3 ####

        end_x = start_x + box_width
        end_y = start_y + box_height

        label = "{}: {:.2f}%".format(label, confidence * 100)
        print("Predicted object: {}".format(label))

        box_color = color[predicted_id]
        box_color = [int(c) for c in box_color]

        last_detections.append((start_x, start_y, end_x, end_y, label, box_color))

        cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), box_color, 2)
        cv2.putText(frame, label, (start_x, start_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    cv2.imshow("Detection Window", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
