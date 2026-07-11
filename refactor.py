import codecs, re

with codecs.open('camera.py', 'r', 'utf-8') as f:
    content = f.read()

pattern1 = re.compile(r'from tensorflow\.keras import Model.*?load_darknet_weights\(yolo, \'models/yolov3\.weights\'\)', re.DOTALL)
content = pattern1.sub('from ultralytics import YOLO\n\nyolo_model = YOLO(\'yolov8n.pt\')', content)

pattern2 = re.compile(r'img = cv2\.cvtColor\(image, cv2\.COLOR_BGR2RGB\).*?image = draw_outputs\(image, \(boxes, scores, classes, nums\), class_names\)', re.DOTALL)
replacement2 = """    results = yolo_model(image, verbose=False)
    count = 0
    mob_status = ""
    person_status = ""
    
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls == 0:
            count += 1
        elif cls == 67:
            print('Mobile Phone detected')
            mob_status = 1
            
    if count == 0:
        print('No person detected')
        person_status = 1
    elif count > 1: 
        print('More than one person detected')
        person_status = 2
    else:
        print('Normal')
        person_status = 0 
        
    image = results[0].plot()"""
content = pattern2.sub(replacement2, content)

with codecs.open('camera.py', 'w', 'utf-8') as f:
    f.write(content)
print('Replaced successfully')
