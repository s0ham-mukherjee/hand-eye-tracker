import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -----------------------------
# Initialize Hand Landmarker
# -----------------------------

hand_options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    num_hands=2
)

hands = vision.HandLandmarker.create_from_options(hand_options)


# -----------------------------
# Initialize Face Landmarker
# -----------------------------

face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    num_faces=1
)

face_mesh = vision.FaceLandmarker.create_from_options(face_options)


# -----------------------------
# Webcam
# -----------------------------

cap = cv2.VideoCapture(0)


while cap.isOpened():

    success, image = cap.read()

    if not success:
        break


    # Mirror image
    image = cv2.flip(image, 1)


    # Convert OpenCV BGR -> RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


    # Convert to MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )


    # Detect hands and face
    hand_result = hands.detect(mp_image)
    face_result = face_mesh.detect(mp_image)



    # -----------------------------
    # Draw Hand Landmarks
    # -----------------------------

    if hand_result.hand_landmarks:

        for hand in hand_result.hand_landmarks:

            for landmark in hand:

                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])

                cv2.circle(
                    image,
                    (x, y),
                    5,
                    (0,255,0),
                    -1
                )


    # -----------------------------
    # Draw Face Mesh Points
    # -----------------------------

    if face_result.face_landmarks:

        for face in face_result.face_landmarks:

            for landmark in face:

                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])

                cv2.circle(
                    image,
                    (x,y),
                    1,
                    (255,0,0),
                    -1
                )


    cv2.imshow(
        "Eye and Hand Tracking",
        image
    )


    # ESC key
    if cv2.waitKey(5) & 0xFF == 27:
        break



cap.release()
cv2.destroyAllWindows()