import cv2
import time

def main():
 cap = cv2.VideoCapture(0)
 if not cap.isOpened():
     raise SystemExit("Could not open camera.")
    

 face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') 
 if face_cascade.empty():
     raise SystemExit("Could not load Haar cascade classifier.")

 prev = time.time()
 try:
     while True:
         ret, frame = cap.read()
         if not ret:
             print("Failed to capture frame from camera. Exiting...")
             break

         frame = cv2.flip(frame, 1)
         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
         faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

         for (x, y, w, h) in faces:
             cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

         now = time.time()
         prev = now

         cv2.putText(frame, f'Faces Detected: {len(faces)}',
                     (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

         cv2.imshow('Face Detection', frame)
         key = cv2.waitKey(1) & 0xFF

         if key == ord('q'):
             break
         elif key == ord('s'):
             cv2.imwrite(f'face_capture_{int(time.time())}.png', frame)
             print("Frame saved.")

 finally:    
  cap.release()
  cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    