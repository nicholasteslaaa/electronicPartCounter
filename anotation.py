import cv2
import os
import numpy as np

img_dir_path =  "dataset/bolt/img"
label_dir_path = "dataset/bolt/label"
img_list = os.listdir(img_dir_path)
label_list = os.listdir(label_dir_path)  # FIX 1: was img_dir_path
counter = 0
is_drawing = False
selected_poly = None

anotation = []
saved_anotation = []

cursor = (0,0)

def is_inside_poly(point,points):
    points = points+[points[0]]
    pts_arr = np.array(points,np.int32)
    pts_arr = pts_arr.reshape((-1,1,2))
    
    distance = cv2.pointPolygonTest(pts_arr,point,measureDist=True)
    return distance >= 1
    
def draw_circle(event, x, y,flags,param):
    global selected_poly,cursor
    x = int(x / DISPLAY_SCALE)  # convert display coords back to original image space
    y = int(y / DISPLAY_SCALE)
    points = (x,y)
    cursor = points
    if (event == cv2.EVENT_LBUTTONDOWN):
        if (is_drawing):                
            anotation.append(points)
        else:
            if (selected_poly is None):
                for pts in saved_anotation:
                    if is_inside_poly(points,pts):
                        selected_poly = pts
            else:
                selected_poly = None
                
def convert_to_yolo_mask(img_width, img_height, class_id, polygon_points):
    normalized_points = []
    for x, y in polygon_points:
        norm_x = x / img_width
        norm_y = y / img_height
        normalized_points.extend([norm_x, norm_y])
    yolo_line = f"{class_id} " + " ".join([f"{coord:.6f}" for coord in normalized_points])
    return yolo_line

def convert_yolo_to_polygon(yolo_line, img_width, img_height):
    parts = yolo_line.strip().split()
    if not parts:
        return None, []
    
    class_id = int(parts[0])
    coords = [float(x) for x in parts[1:]]
    pixel_points = []
    for i in range(0, len(coords), 2):
        x_pixel = int(round(coords[i] * img_width))
        y_pixel = int(round(coords[i+1] * img_height))
        pixel_points.append((x_pixel, y_pixel))
        
    return class_id, pixel_points

       
def render_poly(frame,points,color):
    global cursor
    points = points+[points[0]]
    pts_arr = np.array(points,np.int32)
    pts_arr = pts_arr.reshape((-1,1,2))
    cv2.polylines(frame,[pts_arr],isClosed=False,color=color, thickness=2)
           
def write_txt(filename,mask):
    with open(filename, "w") as file:
        file.write("\n".join([str(i) for i in mask]))

def read_txt(filename):
    content_text = None
    with open(filename, "r") as file:
        content_text = file.read()
    
    return content_text.split("\n")

def save(filename):
    name,ext = os.path.splitext(filename)
    label_filepath = os.path.join(label_dir_path, f"{name}.txt")    
    if (len(saved_anotation) > 0):
        yolo_mask = [convert_to_yolo_mask(w,h,0,i) for i in saved_anotation]
        write_txt(label_filepath,yolo_mask)
    elif(os.path.exists(label_filepath)):
        os.remove(label_filepath)


DISPLAY_SCALE = 0.5  # change to resize window without affecting annotation coords

cv2.namedWindow("anotate")
cv2.setMouseCallback("anotate",draw_circle)

img_filename = img_list[counter]
img_path = os.path.join(img_dir_path,img_filename)
frame = cv2.imread(img_path)

h, w = frame.shape[:2]  # FIX 2: OpenCV shape is (height, width), was swapped
    
anotation.clear()         # FIX 4: clear in-progress annotation on image switch
saved_anotation.clear()
img_name, img_ext = os.path.splitext(img_list[counter])
if f"{img_name}.txt" in list(os.listdir(label_dir_path)):
    txt_file = read_txt((os.path.join(label_dir_path,f"{img_name}.txt")))
    saved_anotation = [convert_yolo_to_polygon(i,w,h)[1] for i in txt_file]

while True:
    img_filename = img_list[counter]
    img_path = os.path.join(img_dir_path,img_filename)
    frame = cv2.imread(img_path)
    
    h, w = frame.shape[:2]  # FIX 2: OpenCV shape is (height, width), was swapped
    
    cv2.putText(frame,str(len(saved_anotation)),(0,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),1)
    cv2.putText(frame,f"{counter+1}/{len(img_list)}",(0,60),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),1)
    cv2.putText(frame,img_filename,(0,90),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),1)

    
    for point in anotation:
        cv2.circle(frame,point,4,(0,255,255),-1)
    
    
    if (is_drawing):
        cv2.circle(frame,cursor,4,(0,255,255),-1)
    
    if(len(anotation) > 1):
        render_poly(frame,anotation+[cursor],(0,0,255))
    elif(len(anotation) > 0):
        cv2.line(frame,anotation[0],cursor,(0,0,255),1,1)
        
    
    for poly in saved_anotation:
        color = (0,255,0)
        if (poly == selected_poly):
            color = (0,0,255)
        render_poly(frame,poly,color)
    

    
    display_frame = cv2.resize(frame, (0, 0), fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    cv2.imshow("anotate",display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("a"):
        counter -= 1
        counter %= len(img_list)  # FIX 3: negative modulo was unnecessary and confusing
        save(img_filename)
        
        anotation.clear()         # FIX 4: clear in-progress annotation on image switch
        saved_anotation.clear()
        img_name, img_ext = os.path.splitext(img_list[counter])
        if f"{img_name}.txt" in list(os.listdir(label_dir_path)):
            txt_file = read_txt((os.path.join(label_dir_path,f"{img_name}.txt")))
            saved_anotation = [convert_yolo_to_polygon(i,w,h)[1] for i in txt_file]
        
    if key == ord("d"):
        counter += 1
        counter %= len(img_list)
        save(img_filename)
        
        anotation.clear()         # FIX 4: clear in-progress annotation on image switch
        saved_anotation.clear()
        img_name, img_ext = os.path.splitext(img_list[counter])
        if f"{img_name}.txt" in list(os.listdir(label_dir_path)):
            txt_file = read_txt((os.path.join(label_dir_path,f"{img_name}.txt")))
            saved_anotation = [convert_yolo_to_polygon(i,w,h)[1] for i in txt_file]
            
            
        
    if key == ord("n"):
        is_drawing = not is_drawing
        if (not is_drawing and len(anotation) > 2):
            saved_anotation.append(anotation.copy())
            anotation.clear()
            
    if key == ord("z"):
        if len(anotation) > 0:
            anotation.pop(-1)
            
    if key == ord("x"):
        if selected_poly is not None:
            # FIX 5: was comparing saved_anotation[idx]==pts (always True), now compares to selected_poly
            for idx, pts in enumerate(saved_anotation):
                if pts == selected_poly:
                    saved_anotation.pop(idx)
                    break
            
            selected_poly = None
            save(img_filename)
            
    if key == ord("s"):
        save(img_filename)
                
    if key == ord("q"):
        save(img_filename)
        break
 
cv2.destroyAllWindows()