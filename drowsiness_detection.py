import cv2, dlib, winsound
from scipy.spatial import distance

# Load model
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

EAR_THRESH = 0.25
MAR_THRESH = 0.7
FRAME_THRESH = 15
ear_count = mar_count = 0


def ear(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2 * C)


def mar(mouth):
    A = distance.euclidean(mouth[13], mouth[19])
    B = distance.euclidean(mouth[14], mouth[18])
    C = distance.euclidean(mouth[15], mouth[17])
    D = distance.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (3 * D)


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for face in detector(gray):
        shape = predictor(gray, face)
        l_eye = [(shape.part(i).x, shape.part(i).y) for i in range(42, 48)]
        r_eye = [(shape.part(i).x, shape.part(i).y) for i in range(36, 42)]
        mouth = [(shape.part(i).x, shape.part(i).y) for i in range(48, 68)]

        e = (ear(l_eye) + ear(r_eye)) / 2
        m = mar(mouth)

        if e < EAR_THRESH:
            ear_count += 1
            if ear_count >= FRAME_THRESH:
                cv2.putText(frame, "DROWSINESS!", (10, 30), 0, 1, (0, 0, 255), 2)
                winsound.Beep(1000, 300)
        else:
            ear_count = 0

        if m > MAR_THRESH:
            mar_count += 1
            if mar_count >= FRAME_THRESH:
                cv2.putText(frame, "YAWNING!", (10, 60), 0, 1, (255, 0, 0), 2)
                winsound.Beep(1500, 300)
        else:
            mar_count = 0

    cv2.imshow("Alert", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
