import os
import cv2
from datetime import datetime

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

save_path = "dataset/bolt"
if not os.path.exists(save_path):
    os.makedirs(save_path)

counter = len(os.listdir(save_path))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        break
    original_frame = frame.copy()
    
    # width, height
    dim = (1280//2, 720//2)
    frame = cv2.resize(original_frame, dim, interpolation=cv2.INTER_AREA)
    
    cv2.putText(frame,str(counter),(0,50),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,255),2)
    
    cv2.imshow("capt",frame)
    
    key = cv2.waitKey(1) & 0xFF
    if (key == ord("q")):
        break
    if (key == ord("s")):   
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        filename = f"{save_path}/{timestamp}.jpg"
        
        cv2.imwrite(filename, original_frame)
        print(f"Saved: {filename}")
        counter += 1

cap.release()
cv2.destroyAllWindows()